var pacmanRLGhostVariants = (function() {
    var enabled = true;
    var rng = null;
    var scatterBrainChance = 0.0;
    var variantOverride = null;

    var makeRng = function(seed) {
        var s = (seed >>> 0) || 1;
        return function() {
            s = (1664525 * s + 1013904223) >>> 0;
            return s / 4294967296;
        };
    };

    var randInt = function(a, b) {
        return Math.floor(rng() * (b - a + 1)) + a;
    };

    var makeSchedule = function() {
        var mapping = {};
        var t = 0;
        var p;
        var phases = randInt(4, 8);
        for (p = 0; p < phases; p++) {
            if (p % 2 === 0) {
                t += randInt(4, 10) * 60;
                mapping[t] = GHOST_CMD_CHASE;
            } else {
                t += randInt(8, 22) * 60;
                mapping[t] = GHOST_CMD_SCATTER;
            }
        }
        return mapping;
    };

    var installScatterBrainHook = (function() {
        var installed = false;
        var original = null;
        return function() {
            if (installed) return;
            if (typeof Ghost === "undefined") return;
            original = Ghost.prototype.isScatterBrain;
            Ghost.prototype.isScatterBrain = function() {
                if (enabled && scatterBrainChance > 0 && ghostCommander.getCommand() == GHOST_CMD_SCATTER) {
                    if (rng && rng() < scatterBrainChance) return true;
                }
                return original.call(this);
            };
            installed = true;
        };
    })();

    var chooseScaredTurn = function(openTiles) {
        var candidates = [];
        var i;
        for (i = 0; i < 4; i++) {
            if (openTiles[i]) candidates.push(i);
        }
        if (candidates.length === 0) return DIR_LEFT;
        return candidates[Math.floor(rng() * candidates.length)];
    };

    var applyEpisodeRandomization = function(episodeId) {
        if (!enabled) return;
        rng = makeRng((episodeId * 1103515245 + 12345) >>> 0);
        installScatterBrainHook();

        var variant = variantOverride === null ? randInt(0, 2) : variantOverride;
        if (variant === 0) {
            ghostCommander.clearOverrideTimes();
            scatterBrainChance = 0.0;
        } else if (variant === 1) {
            ghostCommander.setOverrideTimes(makeSchedule());
            scatterBrainChance = 0.15;
        } else {
            ghostCommander.setOverrideTimes(makeSchedule());
            scatterBrainChance = 0.35;
        }
    };

    return {
        setEnabled: function(on) { enabled = !!on; },
        isEnabled: function() { return enabled; },
        getVariantCount: function() { return 3; },
        setVariantOverride: function(v) {
            if (v === null || v === undefined) variantOverride = null;
            else variantOverride = Math.max(0, Math.min(2, v | 0));
        },
        applyEpisodeRandomization: applyEpisodeRandomization,
        chooseScaredTurn: function(openTiles) {
            if (!rng) rng = makeRng(1);
            return chooseScaredTurn(openTiles);
        },
    };
})();
