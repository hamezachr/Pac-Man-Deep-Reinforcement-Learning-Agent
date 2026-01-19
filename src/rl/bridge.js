var pacmanRLBridge = (function() {
    var ws = null;
    var url = "ws://127.0.0.1:8765";
    var connected = false;
    var pending = null;
    var lastSentAt = 0;
    var lastReceivedAt = 0;
    var lastAction = DIR_LEFT;
    var lastQ = null;
    var lastInfo = null;

    var sendJson = function(obj) {
        if (!ws || ws.readyState !== 1) return;
        ws.send(JSON.stringify(obj));
    };

    var connect = function(nextUrl) {
        if (nextUrl) url = nextUrl;
        if (ws && (ws.readyState === 0 || ws.readyState === 1)) return;

        ws = new WebSocket(url);
        ws.binaryType = "arraybuffer";

        ws.onopen = function() {
            connected = true;
            sendJson({ type: "hello", action_space: 4, obs_mode: pacmanRLEnv && pacmanRLEnv.getObsMode ? pacmanRLEnv.getObsMode() : "state" });
        };
        ws.onclose = function() {
            connected = false;
            pending = null;
        };
        ws.onerror = function() {
            connected = false;
            pending = null;
        };
        ws.onmessage = function(evt) {
            var msg;
            try {
                msg = JSON.parse(evt.data);
            } catch (e) {
                return;
            }
            if (msg.type === "action") {
                lastAction = msg.action;
                lastQ = msg.q_values || null;
                lastInfo = msg.info || null;
                lastReceivedAt = performance && performance.now ? performance.now() : Date.now();
                if (typeof pacmanRL !== "undefined" && pacmanRL.onBridgeAction) {
                    pacmanRL.onBridgeAction(msg);
                } else if (typeof pacmanRL !== "undefined" && pacmanRL.isEnabled && pacmanRL.isEnabled()) {
                    if (typeof pacman !== "undefined" && pacman && pacman.setInputDir) {
                        pacman.setInputDir(lastAction);
                    }
                }
                if (pending) {
                    var resolve = pending;
                    pending = null;
                    resolve(msg);
                }
            }
        };
    };

    var sendStep = function(stepPayload) {
        if (!connected) return;
        sendJson(stepPayload);
        lastSentAt = performance && performance.now ? performance.now() : Date.now();
    };

    var requestAction = function(stepPayload) {
        if (!connected) return Promise.resolve({ type: "action", action: lastAction });
        sendJson(stepPayload);
        lastSentAt = performance && performance.now ? performance.now() : Date.now();
        if (pending) return Promise.resolve({ type: "action", action: lastAction });
        return new Promise(function(resolve) {
            pending = resolve;
        });
    };

    return {
        connect: connect,
        isConnected: function() { return connected; },
        sendStep: sendStep,
        requestAction: requestAction,
        getLastAction: function() { return lastAction; },
        getLastQ: function() { return lastQ; },
        getLastInfo: function() { return lastInfo; },
        getLastSentAt: function() { return lastSentAt; },
        getLastReceivedAt: function() { return lastReceivedAt; },
    };
})();
