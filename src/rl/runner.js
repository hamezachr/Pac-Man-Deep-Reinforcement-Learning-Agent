var pacmanRLRunner = (function() {
    var running = false;
    var evaluating = false;
    var renderEnabled = true;
    var renderEvery = 2;
    var stepsPerYield = 32;

    var totalSteps = 0;
    var stepsAtLastTick = 0;
    var lastTickMs = 0;
    var epsCount = 0;
    var wins = 0;
    var losses = 0;
    var lastEpisodeScore = 0;
    var evalSummary = null;

    var ui = null;

    var sleep0 = function() {
        return new Promise(function(resolve) {
            setTimeout(resolve, 0);
        });
    };

    var ensureUI = function() {
        if (ui) return;
        ui = document.createElement("div");
        ui.style.position = "fixed";
        ui.style.right = "8px";
        ui.style.top = "8px";
        ui.style.zIndex = 9999;
        ui.style.background = "rgba(0,0,0,0.6)";
        ui.style.color = "#fff";
        ui.style.fontFamily = "monospace";
        ui.style.fontSize = "12px";
        ui.style.padding = "8px";
        ui.style.width = "280px";

        ui.innerHTML =
            "<div style='display:flex;justify-content:space-between;align-items:center'>" +
            "<div>RL Runner</div>" +
            "<div>" +
            "<button id='rlbtn' style='font-size:12px;margin-right:6px'>Start</button>" +
            "<button id='rleval' style='font-size:12px'>Eval</button>" +
            "</div>" +
            "</div>" +
            "<div style='margin-top:8px'>stepsPerYield <input id='rl_spy' type='range' min='1' max='512' value='32'/> <span id='rl_spy_v'>32</span></div>" +
            "<div>renderEvery <input id='rl_re' type='range' min='1' max='60' value='2'/> <span id='rl_re_v'>2</span></div>" +
            "<div><label><input id='rl_rend' type='checkbox' checked/> render</label></div>" +
            "<div style='margin-top:8px'>evalEpisodes <input id='rl_eval_n' type='number' min='1' max='10000' value='200' style='width:90px'/> </div>" +
            "<div style='margin-top:8px' id='rl_stats'></div>";

        document.body.appendChild(ui);

        var btn = ui.querySelector("#rlbtn");
        btn.onclick = function() {
            if (running) pacmanRLRunner.stop();
            else pacmanRLRunner.start();
        };

        var ev = ui.querySelector("#rleval");
        ev.onclick = function() {
            var n = parseInt(ui.querySelector("#rl_eval_n").value, 10);
            if (!n || n < 1) n = 20;
            pacmanRLRunner.evaluate(n);
        };

        var spy = ui.querySelector("#rl_spy");
        var spyv = ui.querySelector("#rl_spy_v");
        spy.oninput = function() {
            stepsPerYield = parseInt(spy.value, 10);
            spyv.textContent = String(stepsPerYield);
        };

        var re = ui.querySelector("#rl_re");
        var rev = ui.querySelector("#rl_re_v");
        re.oninput = function() {
            renderEvery = parseInt(re.value, 10);
            rev.textContent = String(renderEvery);
        };

        var rend = ui.querySelector("#rl_rend");
        rend.onchange = function() {
            renderEnabled = !!rend.checked;
        };
    };

    var updateStats = function() {
        if (!ui) return;
        var stats = ui.querySelector("#rl_stats");
        var now = performance.now();
        if (lastTickMs === 0) lastTickMs = now;
        var dt = (now - lastTickMs) / 1000;
        var dsteps = totalSteps - stepsAtLastTick;
        var sps = dt > 0 ? (dsteps / dt) : 0;
        stepsAtLastTick = totalSteps;
        lastTickMs = now;

        var extra = "";
        if (typeof pacmanRLBridge !== "undefined" && pacmanRLBridge.getLastInfo) {
            var info = pacmanRLBridge.getLastInfo();
            if (info && info.evo && info.evo.enabled) {
                extra =
                    "<br/><br/>evo gen=" + info.evo.gen +
                    "<br/>evo agent=" + info.evo.agent + "/" + info.evo.population +
                    "<br/>evo agentEp=" + info.evo.agent_ep + "/" + info.evo.episodes_per_agent +
                    "<br/>evo best=" + (info.evo.best === null || info.evo.best === undefined ? "n/a" : Number(info.evo.best).toFixed(1));
            }
        }

        stats.innerHTML =
            "running=" + running +
            "<br/>evaluating=" + evaluating +
            "<br/>steps=" + totalSteps +
            "<br/>steps/s=" + sps.toFixed(1) +
            "<br/>episodes=" + epsCount +
            "<br/>wins=" + wins +
            "<br/>losses=" + losses +
            "<br/>lastScore=" + lastEpisodeScore +
            (evalSummary ? "<br/><br/>eval win%=" + evalSummary.winRate.toFixed(1) + "<br/>eval score/min=" + evalSummary.scorePerMin.toFixed(1) : "") +
            extra;
    };

    var renderFrame = function() {
        if (!renderEnabled) return;
        renderer.beginFrame();
        state.draw();
        if (hud.isValidState()) {
            renderer.renderFunc(hud.draw);
        }
        renderer.endFrame();
    };

    var stepLoop = async function() {
        pacmanRL.enable(true);
        pacmanRLEnv.reset();
        pacmanRLBridge.connect();

        executive.stop();

        var after;
        var rewardAcc = 0.0;
        var computeActionMask = function() {
            var mask = [0, 0, 0, 0];
            var i;
            for (i = 0; i < 4; i++) {
                var dir = {};
                setDirFromEnum(dir, i);
                mask[i] = isNextTileFloor(pacman.tile, dir) ? 1 : 0;
            }
            return mask;
        };
        var isDecisionPoint = function() {
            return pacman.distToMid.x === 0 && pacman.distToMid.y === 0;
        };
        var initObs = pacmanRLEnv.getObservation();
        var initPayload = {
            type: "step",
            episode_id: pacmanRLEnv.getEpisodeId(),
            obs_mode: pacmanRLEnv.getObsMode(),
            obs: initObs,
            action_mask: computeActionMask(),
            reward: 0.0,
            done: 0,
            reward_terms: { deltaScore: 0, survival: 0, terminal: 0 },
            score: getScore(),
            level: level,
            expert_action: null,
            train: 1,
            greedy: 0,
        };
        var msg = await pacmanRLBridge.requestAction(initPayload);
        if (msg && msg.action !== undefined) {
            if (typeof pacmanRL !== "undefined" && pacmanRL.onBridgeAction) pacmanRL.onBridgeAction(msg);
            else pacman.setInputDir(msg.action);
        }

        var localSteps = 0;

        while (running) {
            state.update();
            totalSteps++;
            localSteps++;

            after = pacmanRLEnv.onAfterPlayUpdate();
            rewardAcc += after.reward;
            if (typeof pacmanRLOverlay !== "undefined" && pacmanRLOverlay.updateRewardTerms) {
                pacmanRLOverlay.updateRewardTerms(after.rewardTerms);
            }

            if (after.done || isDecisionPoint()) {
                var obs = pacmanRLEnv.getObservation();
                var payload = {
                    type: "step",
                    episode_id: pacmanRLEnv.getEpisodeId(),
                    obs_mode: pacmanRLEnv.getObsMode(),
                    obs: obs,
                    action_mask: computeActionMask(),
                    expert_action: null,
                    reward: rewardAcc,
                    done: after.done ? 1 : 0,
                    reward_terms: after.rewardTerms,
                    score: getScore(),
                    level: level,
                    train: 1,
                    greedy: 0,
                };
                rewardAcc = 0.0;
                msg = await pacmanRLBridge.requestAction(payload);
                if (msg && msg.action !== undefined) {
                    if (typeof pacmanRL !== "undefined" && pacmanRL.onBridgeAction) pacmanRL.onBridgeAction(msg);
                    else pacman.setInputDir(msg.action);
                }
            }

            if (after.done) {
                epsCount++;
                lastEpisodeScore = getScore();
                if (after.terminalType === "win") wins++;
                if (after.terminalType === "death") losses++;
                pacmanRLEnv.reset();
                rewardAcc = 0.0;

                initObs = pacmanRLEnv.getObservation();
                initPayload.episode_id = pacmanRLEnv.getEpisodeId();
                initPayload.obs_mode = pacmanRLEnv.getObsMode();
                initPayload.obs = initObs;
                initPayload.score = getScore();
                initPayload.level = level;
                msg = await pacmanRLBridge.requestAction(initPayload);
                if (msg && msg.action !== undefined) {
                    if (typeof pacmanRL !== "undefined" && pacmanRL.onBridgeAction) pacmanRL.onBridgeAction(msg);
                    else pacman.setInputDir(msg.action);
                }
            }

            if (renderEnabled && (totalSteps % renderEvery === 0)) {
                renderFrame();
            }

            if (localSteps >= stepsPerYield) {
                localSteps = 0;
                updateStats();
                await sleep0();
            }
        }
    };

    var evalLoop = async function(episodesPerVariant) {
        if (evaluating) return;
        ensureUI();
        evaluating = true;
        evalSummary = null;
        updateStats();

        var variantCount = (typeof pacmanRLGhostVariants !== "undefined" && pacmanRLGhostVariants.getVariantCount) ? pacmanRLGhostVariants.getVariantCount() : 1;
        var totalEvalEpisodes = 0;
        var totalEvalWins = 0;
        var totalEvalScore = 0;
        var totalEvalSteps = 0;

        var v;
        for (v = 0; v < variantCount; v++) {
            if (typeof pacmanRLGhostVariants !== "undefined" && pacmanRLGhostVariants.setVariantOverride) {
                pacmanRLGhostVariants.setVariantOverride(v);
            }

            pacmanRL.enable(true);
            pacmanRLEnv.reset();
            pacmanRLBridge.connect();
            executive.stop();

            var computeActionMask = function() {
                var mask = [0, 0, 0, 0];
                var i;
                for (i = 0; i < 4; i++) {
                    var dir = {};
                    setDirFromEnum(dir, i);
                    mask[i] = isNextTileFloor(pacman.tile, dir) ? 1 : 0;
                }
                return mask;
            };
            var initObs = pacmanRLEnv.getObservation();
            var initPayload = {
                type: "step",
                episode_id: pacmanRLEnv.getEpisodeId(),
                obs_mode: pacmanRLEnv.getObsMode(),
                obs: initObs,
                action_mask: computeActionMask(),
                reward: 0.0,
                done: 0,
                reward_terms: { deltaScore: 0, survival: 0, terminal: 0 },
                score: getScore(),
                level: level,
                train: 0,
                greedy: 1,
            };
            var msg = await pacmanRLBridge.requestAction(initPayload);
            if (msg && msg.action !== undefined) {
                if (typeof pacmanRL !== "undefined" && pacmanRL.onBridgeAction) pacmanRL.onBridgeAction(msg);
                else pacman.setInputDir(msg.action);
            }

            var episodesDone = 0;
            var localSteps = 0;
            while (episodesDone < episodesPerVariant) {
                state.update();
                totalEvalSteps++;
                localSteps++;

                var after = pacmanRLEnv.onAfterPlayUpdate();
                var obs = pacmanRLEnv.getObservation();
                var payload = {
                    type: "step",
                    episode_id: pacmanRLEnv.getEpisodeId(),
                    obs_mode: pacmanRLEnv.getObsMode(),
                    obs: obs,
                    action_mask: computeActionMask(),
                    reward: after.reward,
                    done: after.done ? 1 : 0,
                    reward_terms: after.rewardTerms,
                    score: getScore(),
                    level: level,
                    train: 0,
                    greedy: 1,
                };
                msg = await pacmanRLBridge.requestAction(payload);
                if (msg && msg.action !== undefined) {
                    if (typeof pacmanRL !== "undefined" && pacmanRL.onBridgeAction) pacmanRL.onBridgeAction(msg);
                    else pacman.setInputDir(msg.action);
                }

                if (renderEnabled && (totalEvalSteps % renderEvery === 0)) {
                    renderFrame();
                }

                if (after.done) {
                    totalEvalEpisodes++;
                    episodesDone++;
                    totalEvalScore += getScore();
                    if (after.terminalType === "win") totalEvalWins++;
                    pacmanRLEnv.reset();

                    initObs = pacmanRLEnv.getObservation();
                    initPayload.episode_id = pacmanRLEnv.getEpisodeId();
                    initPayload.obs_mode = pacmanRLEnv.getObsMode();
                    initPayload.obs = initObs;
                    initPayload.score = getScore();
                    initPayload.level = level;
                    msg = await pacmanRLBridge.requestAction(initPayload);
                    if (msg && msg.action !== undefined) {
                        if (typeof pacmanRL !== "undefined" && pacmanRL.onBridgeAction) pacmanRL.onBridgeAction(msg);
                        else pacman.setInputDir(msg.action);
                    }
                }

                if (localSteps >= stepsPerYield) {
                    localSteps = 0;
                    updateStats();
                    await sleep0();
                }
            }
        }

        if (typeof pacmanRLGhostVariants !== "undefined" && pacmanRLGhostVariants.setVariantOverride) {
            pacmanRLGhostVariants.setVariantOverride(null);
        }

        var winRate = totalEvalEpisodes > 0 ? (100.0 * totalEvalWins / totalEvalEpisodes) : 0.0;
        var scorePerMin = totalEvalSteps > 0 ? (totalEvalScore * 3600.0 / totalEvalSteps) : 0.0;
        evalSummary = { winRate: winRate, scorePerMin: scorePerMin };
        evaluating = false;
        updateStats();
        executive.start();
    };

    return {
        start: function() {
            ensureUI();
            if (running) return;
            running = true;
            ui.querySelector("#rlbtn").textContent = "Stop";
            stepLoop();
        },
        stop: function() {
            if (!running) return;
            running = false;
            if (ui) ui.querySelector("#rlbtn").textContent = "Start";
            executive.start();
        },
        evaluate: function(episodesPerVariant) {
            if (running) this.stop();
            evalLoop(episodesPerVariant || 20);
        },
        isRunning: function() {
            return running;
        },
    };
})();
