var pacmanRLOverlay = (function() {
    var enabled = true;
    var lastRewardTerms = null;
    var lastAction = null;
    var lastQ = null;
    var lastInfo = null;
    var lastServerAction = null;
    var wsConnected = false;
    var wsLagMs = null;

    var actionName = function(a) {
        if (a === DIR_UP) return "UP";
        if (a === DIR_RIGHT) return "RIGHT";
        if (a === DIR_DOWN) return "DOWN";
        if (a === DIR_LEFT) return "LEFT";
        return "NONE";
    };

    var drawThreat = function(ctx) {
        var i, g;
        for (i = 0; i < 4; i++) {
            g = ghosts[i];
            if (g.mode !== GHOST_OUTSIDE) continue;
            if (g.scared) continue;
            var d = Math.abs(g.tile.x - pacman.tile.x) + Math.abs(g.tile.y - pacman.tile.y);
            var a = Math.exp(-d / 6);
            ctx.save();
            ctx.globalAlpha = Math.min(0.6, a);
            ctx.strokeStyle = "#F00";
            ctx.lineWidth = 2;
            ctx.beginPath();
            ctx.arc(g.pixel.x, g.pixel.y, tileSize * 2.2, 0, Math.PI * 2);
            ctx.stroke();
            ctx.restore();
        }
    };

    var drawPredictedPath = function(ctx) {
        var a = lastAction;
        if (a === null || a === undefined) return;
        var dirNow = {};
        setDirFromEnum(dirNow, pacman.dirEnum);
        var dirNext = {};
        setDirFromEnum(dirNext, a);

        var cx = pacman.tile.x * tileSize + midTile.x;
        var cy = pacman.tile.y * tileSize + midTile.y;

        ctx.save();
        ctx.lineWidth = 3;

        if (pacman.distToMid.x !== 0 || pacman.distToMid.y !== 0) {
            ctx.strokeStyle = "#FF0";
            ctx.setLineDash([6, 4]);
            ctx.beginPath();
            ctx.moveTo(pacman.pixel.x, pacman.pixel.y);
            ctx.setLineDash([6, 4]);
            ctx.lineTo(cx, cy);
            ctx.stroke();
            ctx.setLineDash([]);
        }

        ctx.strokeStyle = "#0F0";
        ctx.beginPath();
        ctx.moveTo(cx, cy);
        var x = pacman.tile.x;
        var y = pacman.tile.y;
        var steps = 0;
        while (steps < 12) {
            if (!map.isFloorTile(x + dirNext.x, y + dirNext.y)) break;
            x += dirNext.x;
            y += dirNext.y;
            ctx.lineTo(x * tileSize + midTile.x, y * tileSize + midTile.y);
            steps++;
        }
        ctx.stroke();
        ctx.restore();
    };

    var softmax = function(xs) {
        var i;
        var max = -Infinity;
        for (i = 0; i < xs.length; i++) max = Math.max(max, xs[i]);
        var exps = [];
        var sum = 0;
        for (i = 0; i < xs.length; i++) {
            exps[i] = Math.exp(xs[i] - max);
            sum += exps[i];
        }
        for (i = 0; i < exps.length; i++) exps[i] /= sum;
        return exps;
    };

    var drawHudText = function(ctx) {
        ctx.save();
        ctx.font = (tileSize - 1) + "px ArcadeR";
        ctx.textAlign = "left";
        ctx.textBaseline = "top";
        ctx.fillStyle = "#FFF";

        var x = 0;
        var y = -mapPad + 2;
        ctx.fillText("AI: " + (pacmanRL && pacmanRL.isEnabled && pacmanRL.isEnabled() ? "ON" : "OFF"), x, y);
        y += tileSize;
        if (typeof pacmanRLBridge !== "undefined") {
            ctx.fillText("WS: " + (wsConnected ? "ON" : "OFF") + (wsLagMs !== null ? (" " + wsLagMs + "ms") : ""), x, y);
            y += tileSize;
        }
        if (lastAction !== null) {
            var aTxt = "A: " + actionName(lastAction);
            if (lastServerAction !== null && lastServerAction !== undefined && lastServerAction !== lastAction) {
                aTxt += " (srv " + actionName(lastServerAction) + ")";
            }
            ctx.fillText(aTxt, x, y);
            y += tileSize;
        }
        if (lastQ && lastQ.length === 4) {
            var p = softmax(lastQ);
            ctx.fillText("C: " + p[Math.max(0, Math.min(3, lastAction))].toFixed(2), x, y);
            y += tileSize;
        }
        if (lastRewardTerms) {
            ctx.fillText("RΔS: " + lastRewardTerms.deltaScore, x, y);
            y += tileSize;
            ctx.fillText("Rterm: " + lastRewardTerms.terminal, x, y);
            y += tileSize;
        }
        if (lastInfo) {
            if (lastInfo.policy !== undefined) {
                ctx.fillText("pol: " + String(lastInfo.policy), x, y);
                y += tileSize;
            }
            if (lastInfo.epsilon !== undefined) {
                ctx.fillText("eps: " + Number(lastInfo.epsilon).toFixed(3), x, y);
                y += tileSize;
            }
            if (lastInfo.loss !== undefined && lastInfo.loss !== null) {
                ctx.fillText("loss: " + Number(lastInfo.loss).toFixed(4), x, y);
                y += tileSize;
            }
        }
        ctx.restore();
    };

    return {
        setEnabled: function(on) { enabled = !!on; },
        isEnabled: function() { return enabled; },
        updateFromBridge: function() {
            if (typeof pacmanRL !== "undefined" && pacmanRL.getDebugInfo) {
                var dbg = pacmanRL.getDebugInfo();
                lastServerAction = dbg.serverAction;
                lastAction = dbg.appliedAction !== null && dbg.appliedAction !== undefined ? dbg.appliedAction : dbg.serverAction;
                lastQ = dbg.q_values;
                lastInfo = dbg.info;
            } else if (typeof pacmanRLBridge !== "undefined") {
                lastAction = pacmanRLBridge.getLastAction();
                lastQ = pacmanRLBridge.getLastQ();
                lastInfo = pacmanRLBridge.getLastInfo ? pacmanRLBridge.getLastInfo() : null;
            }
            if (typeof pacmanRLBridge !== "undefined") {
                wsConnected = pacmanRLBridge.isConnected ? pacmanRLBridge.isConnected() : false;
                var now = performance && performance.now ? performance.now() : Date.now();
                var recv = pacmanRLBridge.getLastReceivedAt ? pacmanRLBridge.getLastReceivedAt() : 0;
                if (!recv) {
                    wsLagMs = null;
                } else {
                    var lag = Math.max(0, Math.floor(now - recv));
                    wsLagMs = lag > 9999 ? 9999 : lag;
                }
            }
        },
        updateRewardTerms: function(terms) {
            lastRewardTerms = terms;
        },
        draw: function(ctx) {
            if (!enabled) return;
            if (!map || !pacman || !ghosts) return;
            this.updateFromBridge();
            drawPredictedPath(ctx);
            drawThreat(ctx);
            drawHudText(ctx);
        },
    };
})();
