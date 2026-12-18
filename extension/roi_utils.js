/* DoomFilter ROI picker: pure geometry/range/capture helpers.
 *
 * Loaded as a classic script before content.js and popup.js (and evaluated
 * directly by tests/extension_harness.mjs under Node). No DOM access here:
 * every function is a pure function of its arguments so geometry decisions
 * (crop clamping, rendered-picture rects, range defaults, screenshot crop
 * math) are unit-testable without a browser.
 */
(function (root) {
  "use strict";

  var MIN_CROP = 0.15;
  var MIN_SPAN_SEC = 2;
  var SHORT_REEL_MIN_SPAN_SEC = 1;
  var SOFT_MAX_SPAN_SEC = 60;

  function finiteNumber(value) {
    var number = Number(value);
    return Number.isFinite(number) ? number : null;
  }

  function clamp(value, low, high) {
    return Math.min(high, Math.max(low, value));
  }

  function normalizeCropBox(box) {
    if (!box || typeof box !== "object") {
      return null;
    }
    var x = finiteNumber(box.x);
    var y = finiteNumber(box.y);
    var w = finiteNumber(box.w);
    var h = finiteNumber(box.h);
    if (x === null || y === null || w === null || h === null) {
      return null;
    }
    x = clamp(x, 0, 1);
    y = clamp(y, 0, 1);
    w = clamp(w, 0, 1 - x);
    h = clamp(h, 0, 1 - y);
    if (w < 0.01 || h < 0.01) {
      return null;
    }
    return { x: x, y: y, w: w, h: h };
  }

  function isFullFrameBox(box) {
    var normalized = normalizeCropBox(box);
    return Boolean(
      normalized &&
        normalized.x <= 0 &&
        normalized.y <= 0 &&
        normalized.w >= 0.999 &&
        normalized.h >= 0.999
    );
  }

  function defaultCropBox() {
    // Centered 68% x 74%: skips top news tickers and bottom chyrons/ads.
    return { x: 0.16, y: 0.1, w: 0.68, h: 0.74 };
  }

  function fullFrameBox() {
    return { x: 0, y: 0, w: 1, h: 1 };
  }

  function clampCropBox(box) {
    var normalized = normalizeCropBox(box) || defaultCropBox();
    var w = clamp(normalized.w, MIN_CROP, 1);
    var h = clamp(normalized.h, MIN_CROP, 1);
    var x = clamp(normalized.x, 0, 1 - w);
    var y = clamp(normalized.y, 0, 1 - h);
    return { x: x, y: y, w: w, h: h };
  }

  function computeRenderedVideoRect(boxRect, videoWidth, videoHeight, objectFit) {
    var boxWidth = Math.max(0, Number(boxRect && boxRect.width) || 0);
    var boxHeight = Math.max(0, Number(boxRect && boxRect.height) || 0);
    var intrinsicWidth = Number(videoWidth) > 0 ? Number(videoWidth) : boxWidth;
    var intrinsicHeight = Number(videoHeight) > 0 ? Number(videoHeight) : boxHeight;
    var fit = objectFit === "cover" || objectFit === "fill" || objectFit === "none" ? objectFit : "contain";
    if (fit === "fill" || intrinsicWidth <= 0 || intrinsicHeight <= 0) {
      return { x: 0, y: 0, width: boxWidth, height: boxHeight };
    }
    var scale;
    if (fit === "cover") {
      scale = Math.max(boxWidth / intrinsicWidth, boxHeight / intrinsicHeight);
    } else if (fit === "none") {
      scale = 1;
    } else {
      scale = Math.min(boxWidth / intrinsicWidth, boxHeight / intrinsicHeight);
    }
    var width = intrinsicWidth * scale;
    var height = intrinsicHeight * scale;
    return {
      x: (boxWidth - width) / 2,
      y: (boxHeight - height) / 2,
      width: width,
      height: height
    };
  }

  function minSpanForDuration(duration) {
    if (!Number.isFinite(duration) || duration <= 0) {
      return 0;
    }
    if (duration < MIN_SPAN_SEC) {
      return Math.min(SHORT_REEL_MIN_SPAN_SEC, duration);
    }
    return MIN_SPAN_SEC;
  }

  function defaultRange(currentTime, duration) {
    var total = finiteNumber(duration);
    if (total === null || total <= 0) {
      return null;
    }
    var now = finiteNumber(currentTime);
    if (now === null) {
      now = 0;
    }
    now = clamp(now, 0, total);
    var start;
    var end;
    if (now <= 2) {
      start = 0;
      end = Math.min(total, 15);
    } else {
      start = Math.max(0, now - 2);
      end = Math.min(total, now + 10);
    }
    return clampRange(start, end, total);
  }

  function clampRange(startSec, endSec, duration) {
    var total = finiteNumber(duration);
    if (total === null || total <= 0) {
      return null;
    }
    var start = finiteNumber(startSec);
    var end = finiteNumber(endSec);
    if (start === null) {
      start = 0;
    }
    if (end === null) {
      end = total;
    }
    start = clamp(start, 0, total);
    end = clamp(end, 0, total);
    if (end < start) {
      var swap = start;
      start = end;
      end = swap;
    }
    if (end - start > SOFT_MAX_SPAN_SEC) {
      end = start + SOFT_MAX_SPAN_SEC;
    }
    var minSpan = minSpanForDuration(total);
    if (end - start < minSpan) {
      end = Math.min(total, start + minSpan);
      if (end - start < minSpan) {
        start = Math.max(0, end - minSpan);
      }
    }
    return { startSec: start, endSec: end };
  }

  function evenlySpacedTimestamps(startSec, endSec, count) {
    var start = finiteNumber(startSec);
    var end = finiteNumber(endSec);
    var total = Math.floor(Number(count) || 1);
    if (start === null || end === null) {
      return [];
    }
    total = clamp(total, 1, 6);
    if (end < start) {
      var swap = start;
      start = end;
      end = swap;
    }
    if (total === 1) {
      return [(start + end) / 2];
    }
    var step = (end - start) / (total - 1);
    var stamps = [];
    for (var i = 0; i < total; i++) {
      stamps.push(start + step * i);
    }
    return stamps;
  }

  function computeScreenshotCrop(input) {
    var rect = (input && input.rect) || {};
    var viewportWidth = Math.max(1, Number(input && input.viewportWidth) || 1);
    var viewportHeight = Math.max(1, Number(input && input.viewportHeight) || 1);
    var shotWidth = Math.max(1, Number(input && input.shotWidth) || viewportWidth);
    var shotHeight = Math.max(1, Number(input && input.shotHeight) || viewportHeight);
    var scaleX = shotWidth / viewportWidth;
    var scaleY = shotHeight / viewportHeight;
    var x = clamp((Number(rect.left) || 0) * scaleX, 0, shotWidth - 1);
    var y = clamp((Number(rect.top) || 0) * scaleY, 0, shotHeight - 1);
    var width = clamp((Number(rect.width) || 0) * scaleX, 1, shotWidth - x);
    var height = clamp((Number(rect.height) || 0) * scaleY, 1, shotHeight - y);
    return {
      x: Math.round(x),
      y: Math.round(y),
      width: Math.max(1, Math.round(width)),
      height: Math.max(1, Math.round(height))
    };
  }

  function formatClock(seconds) {
    var total = Math.max(0, Math.floor(Number(seconds) || 0));
    var minutes = Math.floor(total / 60);
    var secs = total % 60;
    return minutes + ":" + String(secs).padStart(2, "0");
  }

  function formatRangeBadge(startSec, endSec) {
    var start = Math.max(0, Math.floor(Number(startSec) || 0));
    var end = Math.max(0, Math.floor(Number(endSec) || 0));
    var span = Math.max(0, Math.round((Number(endSec) || 0) - (Number(startSec) || 0)));
    return formatClock(start) + " \u2014 " + formatClock(end) + " (" + span + "s)";
  }

  var api = {
    MIN_CROP: MIN_CROP,
    MIN_SPAN_SEC: MIN_SPAN_SEC,
    SHORT_REEL_MIN_SPAN_SEC: SHORT_REEL_MIN_SPAN_SEC,
    SOFT_MAX_SPAN_SEC: SOFT_MAX_SPAN_SEC,
    normalizeCropBox: normalizeCropBox,
    isFullFrameBox: isFullFrameBox,
    defaultCropBox: defaultCropBox,
    fullFrameBox: fullFrameBox,
    clampCropBox: clampCropBox,
    computeRenderedVideoRect: computeRenderedVideoRect,
    defaultRange: defaultRange,
    clampRange: clampRange,
    evenlySpacedTimestamps: evenlySpacedTimestamps,
    computeScreenshotCrop: computeScreenshotCrop,
    formatRangeBadge: formatRangeBadge,
    formatClock: formatClock
  };

  root.DoomFilterROI = api;
  if (typeof module !== "undefined" && module.exports) {
    module.exports = api;
  }
})(typeof globalThis !== "undefined" ? globalThis : this);
