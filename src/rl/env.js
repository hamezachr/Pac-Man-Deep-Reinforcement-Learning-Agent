var pacmanRLEnv = (function() {
    var enabled = false;
    var obsMode = "state";
    var lastScore = 0;
    var lastLives = 0;
    var episodeId = 0;

    var config = {
        survivalReward: 0.0,
        deathPenalty: -500.0,
        winReward: 500.0,
    };

    var resetEpisodeState = function() {
        lastScore = getScore();
        lastLives = extraLives;
        episodeId++;
    };

    var isTerminal = function() {
        return state === deadState || state === finishState;
    };

    var getThreatDist = function() {
        var i, g, best = Infinity;
        for (i = 0; i < 4; i++) {
            g = ghosts[i];
            if (g.mode !== GHOST_OUTSIDE) continue;
            if (g.scared) continue;
            best = Math.min(best, Math.abs(g.tile.x - pacman.tile.x) + Math.abs(g.tile.y - pacman.tile.y));
        }
        return best;
    };

    var buildStateObservation = function() {
        var obs = [];
        obs.push(level);
        obs.push(getScore());
        obs.push(extraLives);
        obs.push(pacman.tile.x, pacman.tile.y, pacman.dirEnum, pacman.nextDirEnum);
        obs.push(energizer.isActive() ? 1 : 0);
        obs.push(0);

        var i, g;
        for (i = 0; i < 4; i++) {
            g = ghosts[i];
            obs.push(g.tile.x, g.tile.y, g.dirEnum, g.mode, g.scared ? 1 : 0, g.elroy ? 1 : 0);
        }

        var threatDist = getThreatDist();
        obs.push(threatDist === Infinity ? 999 : threatDist);
        return obs;
    };

    var buildPixelObservation = function() {
        if (typeof pacmanRLPixels === "undefined") return null;
        return {
            width: pacmanRLPixels.width,
            height: pacmanRLPixels.height,
            gray84_b64: pacmanRLPixels.capture84GrayB64(),
        };
    };

    var computeReward = function(done) {
        var score = getScore();
        var deltaScore = score - lastScore;

        var reward = 0.0;
        reward += deltaScore;
        reward += config.survivalReward;

        var terminalBonus = 0.0;
        var terminalType = null;
        if (done) {
            if (state === finishState) {
                terminalBonus += config.winReward;
                terminalType = "win";
            }
            if (state === deadState) {
                terminalBonus += config.deathPenalty;
                terminalType = "death";
            }
        }
        reward += terminalBonus;

        lastScore = score;
        lastLives = extraLives;

        return {
            reward: reward,
            terms: {
                deltaScore: deltaScore,
                survival: config.survivalReward,
                terminal: terminalBonus,
            },
            terminalType: terminalType,
        };
    };

    var hardResetToPlay = function() {
        clearCheats();
        practiceMode = true;
        turboMode = false;
        level = 0;
        extraLives = Infinity;
        setScore(0);
        setFruitFromGameMode();

        level++;
        if (gameMode == GAME_PACMAN) {
            map = mapPacman;
        }
        else if (gameMode == GAME_MSPACMAN || gameMode == GAME_OTTO) {
            setNextMsPacMap();
        }
        else if (gameMode == GAME_COOKIE) {
            setNextCookieMap();
        }
        map.resetCurrent();
        fruit.onNewLevel();
        renderer.drawMap();

        ghostReleaser.onNewLevel();
        elroyTimer.onNewLevel();

        var i;
        for (i = 0; i < 5; i++) actors[i].reset();
        ghostCommander.reset();
        fruit.reset();
        energizer.reset();
        map.resetTimeEaten();
        vcr.init();
        vcr.reset();

        state = playState;
        state.init();
        resetEpisodeState();
        if (typeof pacmanRLGhostVariants !== "undefined" && pacmanRLGhostVariants.applyEpisodeRandomization) {
            pacmanRLGhostVariants.applyEpisodeRandomization(episodeId);
        }
    };

    return {
        enable: function(on) {
            enabled = !!on;
            if (enabled) {
                resetEpisodeState();
            }
        },
        isEnabled: function() {
            return enabled;
        },
        reset: function() {
            hardResetToPlay();
        },
        getEpisodeId: function() {
            return episodeId;
        },
        getConfig: function() {
            return config;
        },
        setConfig: function(next) {
            var k;
            for (k in next) {
                config[k] = next[k];
            }
        },
        getObservation: function() {
            if (obsMode === "pixels") {
                return buildPixelObservation();
            }
            return buildStateObservation();
        },
        getObsMode: function() {
            return obsMode;
        },
        setObsMode: function(mode) {
            obsMode = mode === "pixels" ? "pixels" : "state";
        },
        onAfterPlayUpdate: function() {
            if (!enabled) return null;
            var done = isTerminal();
            var out = computeReward(done);
            return {
                done: done,
                reward: out.reward,
                rewardTerms: out.terms,
                terminalType: out.terminalType,
            };
        },
    };
})();
