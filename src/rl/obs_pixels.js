var pacmanRLPixels = (function() {
    var w = 84;
    var h = 84;
    var off = document.createElement("canvas");
    off.width = w;
    off.height = h;
    var offCtx = off.getContext("2d");

    var toBase64 = function(bytes) {
        var chunkSize = 0x8000;
        var parts = [];
        var i;
        for (i = 0; i < bytes.length; i += chunkSize) {
            parts.push(String.fromCharCode.apply(null, bytes.subarray(i, i + chunkSize)));
        }
        return btoa(parts.join(""));
    };

    var capture84Gray = function() {
        offCtx.drawImage(canvas, 0, 0, w, h);
        var data = offCtx.getImageData(0, 0, w, h).data;
        var out = new Uint8Array(w * h);
        var i, j;
        for (i = 0, j = 0; i < data.length; i += 4, j++) {
            out[j] = (data[i] * 0.299 + data[i + 1] * 0.587 + data[i + 2] * 0.114) | 0;
        }
        return out;
    };

    return {
        width: w,
        height: h,
        capture84Gray: capture84Gray,
        capture84GrayB64: function() {
            return toBase64(capture84Gray());
        },
    };
})();

