var pacmanRL = (function() {
    var enabled = false;
    var lastStepSentEpisodeId = null;
    var lastFallbackAt = 0;

    var lastServerAction = null;
    var lastAppliedAction = null;
    var lastQ = null;
    var lastInfo = null;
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
        if (!pacman) return false;
        return pacman.distToMid.x === 0 && pacman.distToMid.y === 0;
    };

    var applyAction = function(action) {
        if (action === DIR_UP || action === DIR_RIGHT || action === DIR_DOWN || action === DIR_LEFT) {
            lastAppliedAction = action;
            pacman.setInputDir(action);
        }
    };

    var isGhostDangerous = function(g) {
        if (!g) return false;
        if (g.mode !== GHOST_OUTSIDE) return false;
        if (g.scared) return false;
        return true;
    };

    var willPathHitGhostSoon = function(dirEnum) {
        if (!map || !ghosts || !pacman) return false;
        var dir = {};
        setDirFromEnum(dir, dirEnum);

        var x = pacman.tile.x;
        var y = pacman.tile.y;
        var steps = 0;
        while (steps < 10) {
            if (!map.isFloorTile(x + dir.x, y + dir.y)) break;
            x += dir.x;
            y += dir.y;

            var j;
            for (j = 0; j < 4; j++) {
                var g = ghosts[j];
                if (!isGhostDangerous(g)) continue;
                var d = Math.abs(g.tile.x - x) + Math.abs(g.tile.y - y);
                if (d <= 1) return true;
            }

            steps++;
        }
        return false;
    };

    var chooseSafeFromMask = function(preferred) {
        var mask = computeActionMask();
        if (preferred !== null && preferred !== undefined && mask[preferred]) {
            if (!willPathHitGhostSoon(preferred)) return preferred;
        }

        var best = null;
        var bestScore = -1e9;
        var i;
        for (i = 0; i < 4; i++) {
            if (!mask[i]) continue;
            var dir = {};
            setDirFromEnum(dir, i);
            var nx = pacman.tile.x + dir.x;
            var ny = pacman.tile.y + dir.y;
            var t = map.getTile(nx, ny);
            var dotBonus = (t === "." || t === "o") ? 10 : 0;

            var minThreat = 999;
            var j;
            for (j = 0; j < 4; j++) {
                var g = ghosts[j];
                if (!isGhostDangerous(g)) continue;
                var d = Math.abs(g.tile.x - nx) + Math.abs(g.tile.y - ny);
                if (d < minThreat) minThreat = d;
            }

            var threatScore = minThreat === 999 ? 6 : minThreat;
            var forwardBonus = i === pacman.dirEnum ? 0.25 : 0;
            var pathBad = willPathHitGhostSoon(i) ? -100 : 0;
            var score = dotBonus + threatScore + forwardBonus + pathBad;

            if (score > bestScore) {
                bestScore = score;
                best = i;
            }
        }
        return best;
    };

    var chooseFallbackAction = function() {
        if (!map || !pacman || !ghosts) return null;
        if (pacman.distToMid.x !== 0 || pacman.distToMid.y !== 0) return null;

        return chooseSafeFromMask(null);
    };

    var sendStep = function(after) {
        var obs = pacmanRLEnv.getObservation();
        var obsMode = pacmanRLEnv.getObsMode ? pacmanRLEnv.getObsMode() : "state";
        var expert = chooseFallbackAction();
        var payload = {
            type: "step",
            episode_id: pacmanRLEnv.getEpisodeId(),
            obs_mode: obsMode,
            obs: obs,
            action_mask: computeActionMask(),
            expert_action: expert === null || expert === undefined ? null : expert,
            prev_action: lastAppliedAction === null || lastAppliedAction === undefined ? null : lastAppliedAction,
            reward: rewardAcc,
            done: after.done ? 1 : 0,
            reward_terms: after.rewardTerms,
            score: getScore(),
            level: level,
            train: 1,
            greedy: 0,
        };
        rewardAcc = 0.0;
        if (pacmanRLBridge.sendStep) {
            pacmanRLBridge.sendStep(payload);
            return Promise.resolve(null);
        }
        return pacmanRLBridge.requestAction(payload).then(function(msg) {
            var a = chooseSafeFromMask(msg.action);
            if (a !== null && a !== undefined) applyAction(a);
            return msg;
        });
    };

    var onBridgeAction = function(msg) {
        lastServerAction = msg.action;
        lastQ = msg.q_values || null;
        lastInfo = msg.info || null;
        if (!enabled) return;
        if (!pacman) return;
        var a = chooseSafeFromMask(msg.action);
        if (a !== null && a !== undefined) {
            lastAppliedAction = a;
            applyAction(a);
        }
    };

    return {
        enable: function(on) {
            enabled = !!on;
            pacmanRLEnv.enable(enabled);
            if (enabled) {
                pacmanRLBridge.connect();
            }
        },
        isEnabled: function() { return enabled; },
        onBridgeAction: onBridgeAction,
        getDebugInfo: function() {
            return {
                serverAction: lastServerAction,
                appliedAction: lastAppliedAction,
                q_values: lastQ,
                info: lastInfo,
            };
        },
        reset: function() {
            pacmanRLEnv.reset();
            lastStepSentEpisodeId = null;
            rewardAcc = 0.0;
        },
        onAfterPlayUpdate: function() {
            if (!enabled) return;
            var after = pacmanRLEnv.onAfterPlayUpdate();
            if (!after) return;
            rewardAcc += after.reward;
            if (typeof pacmanRLOverlay !== "undefined" && pacmanRLOverlay.updateRewardTerms) {
                pacmanRLOverlay.updateRewardTerms(after.rewardTerms);
            }
            if (lastStepSentEpisodeId !== pacmanRLEnv.getEpisodeId()) {
                lastStepSentEpisodeId = pacmanRLEnv.getEpisodeId();
            }
            if (after.done || isDecisionPoint()) {
                sendStep(after);
            }

            var now = performance && performance.now ? performance.now() : Date.now();
            var recv = pacmanRLBridge.getLastReceivedAt ? pacmanRLBridge.getLastReceivedAt() : 0;
            var stale = (!pacmanRLBridge.isConnected || !pacmanRLBridge.isConnected()) || (recv && (now - recv > 750));
            if (stale && isDecisionPoint() && now - lastFallbackAt > 100) {
                var a = chooseFallbackAction();
                if (a !== null && a !== undefined) {
                    applyAction(a);
                    lastFallbackAt = now;
                }
            }
            if (after.done) {
                pacmanRLEnv.reset();
                lastStepSentEpisodeId = null;
                rewardAcc = 0.0;
            }
        },
    };
})();

window.addEventListener("keydown", function(e) {
    if (e.key === "L") {
        pacmanRL.enable(!pacmanRL.isEnabled());
    }
    if (e.key === "K") {
        pacmanRL.reset();
    }
    if (e.key === "O" && typeof pacmanRLOverlay !== "undefined") {
        pacmanRLOverlay.setEnabled(!pacmanRLOverlay.isEnabled());
    }
    if (e.key === "I") {
        if (pacmanRLEnv.getObsMode() === "state") pacmanRLEnv.setObsMode("pixels");
        else pacmanRLEnv.setObsMode("state");
    }
    if (e.key === "T" && typeof pacmanRLRunner !== "undefined") {
        if (pacmanRLRunner.isRunning()) pacmanRLRunner.stop();
        else pacmanRLRunner.start();
    }
});
