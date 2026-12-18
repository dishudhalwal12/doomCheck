/*
 * DoomFilter YouTube pot-sniffer (MAIN world, document_start, YouTube only).
 *
 * Passively records YouTube's own /api/timedtext URLs (which carry the
 * Proof-of-Origin `pot=` token the player mints) via PerformanceObserver +
 * resource entries, and — with zero extra network requests — caches timedtext
 * response bodies the player already fetched, via a transparent fetch/XHR spy
 * that only touches /api/timedtext?v= traffic.
 *
 * Exposes:
 *   window.__doomfilterPotUrls[videoId]   -> [{url, lang, hasPot, at}]
 *   window.__doomfilterPotBodies[videoId] -> {text, url, at}  (last 3 videos)
 *
 * The spy never throws into the page, never alters arguments, and returns the
 * original promise/response untouched. Pure accelerator: Tier 1 in popup.js
 * works without it (performance entries + MAIN-world injection fallback).
 */
(function () {
  "use strict";

  var root = window;
  if (root.__doomfilterSnifferInstalled) {
    return;
  }
  root.__doomfilterSnifferInstalled = true;

  var MAX_URLS_PER_VIDEO = 8;
  var MAX_BODY_VIDEOS = 3;

  var potUrls = root.__doomfilterPotUrls || (root.__doomfilterPotUrls = {});
  var potBodies = root.__doomfilterPotBodies || (root.__doomfilterPotBodies = {});
  var transcriptBodies = root.__doomfilterTranscriptBodies || (root.__doomfilterTranscriptBodies = {});
  var bodyVideoOrder = [];
  var transcriptVideoOrder = [];

  function videoIdFromTimedtextUrl(url) {
    var text = String(url || "");
    if (text.indexOf("/api/timedtext") === -1) {
      return null;
    }
    var match = /[?&]v=([A-Za-z0-9_-]{11})/.exec(text);
    return match ? match[1] : null;
  }

  function recordUrl(url, source) {
    try {
      var videoId = videoIdFromTimedtextUrl(url);
      if (!videoId) {
        return;
      }
      var list = potUrls[videoId] || (potUrls[videoId] = []);
      for (var i = 0; i < list.length; i += 1) {
        if (list[i].url === url) {
          return;
        }
      }
      var langMatch = /[?&](?:lang|c)=([^&]+)/.exec(String(url));
      list.push({
        url: String(url),
        lang: langMatch ? decodeURIComponent(langMatch[1]) : "",
        hasPot: String(url).indexOf("pot=") !== -1,
        at: Date.now(),
        source: source || "observer"
      });
      while (list.length > MAX_URLS_PER_VIDEO) {
        list.shift();
      }
    } catch (error) {
      /* Sniffer must never break the page. */
    }
  }

  function currentPageVideoId() {
    try {
      var fromQuery = new URLSearchParams(window.location.search).get("v");
      if (fromQuery) return fromQuery;
      var parts = String(window.location.pathname || "").split("/").filter(Boolean);
      if (parts.length >= 2 && ["shorts", "live", "embed", "v"].indexOf(parts[0]) !== -1) return parts[1];
    } catch (error) { /* ignore */ }
    return null;
  }

  // Decode an XHR response body across responseTypes. YouTube's player
  // fetches timedtext with responseType "arraybuffer" or "json" as often as
  // "text"; all three must be captured or Tier 1a starves.
  function decodeResponseText(xhr) {
    try {
      var response = xhr.response;
      if (typeof response === "string" && response) {
        return response;
      }
      if (response && typeof response === "object") {
        if (typeof ArrayBuffer !== "undefined" &&
            (response instanceof ArrayBuffer ||
             (typeof ArrayBuffer.isView === "function" && ArrayBuffer.isView(response)))) {
          return new TextDecoder("utf-8").decode(response);
        }
        if (xhr.responseType === "json") {
          return JSON.stringify(response);
        }
      }
      if (xhr.responseType === "text" || !xhr.responseType) {
        return String(xhr.responseText || "");
      }
      if (typeof xhr.responseText === "string" && xhr.responseText) {
        return xhr.responseText;
      }
    } catch (error) { /* ignore */ }
    return "";
  }
  root.__doomfilterDecodeBody = decodeResponseText;

  function recordBody(videoId, url, text) {
    try {
      if (!videoId || !text || String(text).length < 40 || String(text).indexOf("<transcript_list") !== -1) {
        return;
      }
      potBodies[videoId] = { text: String(text), url: String(url || ""), at: Date.now() };
      var existing = bodyVideoOrder.indexOf(videoId);
      if (existing !== -1) {
        bodyVideoOrder.splice(existing, 1);
      }
      bodyVideoOrder.push(videoId);
      while (bodyVideoOrder.length > MAX_BODY_VIDEOS) {
        var evict = bodyVideoOrder.shift();
        delete potBodies[evict];
      }
    } catch (error) {
      /* ignore */
    }
  }

  function recordTranscriptBody(text, url) {
    try {
      var videoId = currentPageVideoId();
      if (!videoId || !text || String(text).length < 40) {
        return;
      }
      transcriptBodies[videoId] = { text: String(text), url: String(url || ""), at: Date.now() };
      var existing = transcriptVideoOrder.indexOf(videoId);
      if (existing !== -1) {
        transcriptVideoOrder.splice(existing, 1);
      }
      transcriptVideoOrder.push(videoId);
      while (transcriptVideoOrder.length > MAX_BODY_VIDEOS) {
        var evict = transcriptVideoOrder.shift();
        delete transcriptBodies[evict];
      }
    } catch (error) { /* ignore */ }
  }

  function sweepEntries() {
    try {
      if (typeof performance === "undefined" || !performance.getEntriesByType) {
        return;
      }
      var entries = performance.getEntriesByType("resource") || [];
      for (var i = 0; i < entries.length; i += 1) {
        if (entries[i] && entries[i].name) {
          recordUrl(entries[i].name, "sweep");
        }
      }
    } catch (error) {
      /* ignore */
    }
  }

  // --- PerformanceObserver (buffered) -------------------------------------
  try {
    if (typeof PerformanceObserver !== "undefined") {
      var observer = new PerformanceObserver(function (list) {
        try {
          var entries = list.getEntries();
          for (var i = 0; i < entries.length; i += 1) {
            if (entries[i] && entries[i].name) {
              recordUrl(entries[i].name, "observer");
            }
          }
        } catch (error) {
          /* ignore */
        }
      });
      observer.observe({ type: "resource", buffered: true });
    }
  } catch (error) {
    /* ignore */
  }
  sweepEntries();

  // --- Transparent fetch spy (timedtext bodies only) -----------------------
  try {
    var originalFetch = root.fetch;
    if (typeof originalFetch === "function" && !root.__doomfilterFetchSpy) {
      root.__doomfilterFetchSpy = true;
      root.fetch = function () {
        var args = arguments;
        var result = originalFetch.apply(this, args);
        try {
          var input = args[0];
          var url = "";
          if (typeof input === "string") {
            url = input;
          } else if (input && typeof input.url === "string") {
            url = input.url;
          }
          var videoId = videoIdFromTimedtextUrl(url);
          var isGetTranscript = url.indexOf("/youtubei/v1/get_transcript") !== -1 || url.indexOf("/youtubei/v1/get_panel") !== -1;
          if ((videoId || isGetTranscript) && result && typeof result.then === "function") {
            result.then(function (response) {
              try {
                var readable = response && typeof response.clone === "function" ? response.clone() : response;
                if (readable && typeof readable.text === "function") {
                  readable.text().then(function (text) {
                    if (isGetTranscript) {
                      recordTranscriptBody(text, url);
                    } else {
                      recordBody(videoId, url, text);
                    }
                  }, function () {});
                }
              } catch (error) {
                /* ignore */
              }
            }, function () {});
          }
        } catch (error) {
          /* ignore — spy must be invisible */
        }
        return result;
      };
    }
  } catch (error) {
    /* ignore */
  }

  // --- Transparent XHR spy (timedtext bodies only) -------------------------
  try {
    var XHR = root.XMLHttpRequest;
    if (typeof XHR === "function" && XHR.prototype && typeof XHR.prototype.open === "function" && !root.__doomfilterXhrSpy) {
      root.__doomfilterXhrSpy = true;
      var originalOpen = XHR.prototype.open;
      XHR.prototype.open = function (method, url) {
        try {
          this.__doomfilterUrl = String(url || "");
          var videoId = videoIdFromTimedtextUrl(this.__doomfilterUrl);
          var isGetTranscriptXhr = this.__doomfilterUrl.indexOf("/youtubei/v1/get_transcript") !== -1 || this.__doomfilterUrl.indexOf("/youtubei/v1/get_panel") !== -1;
          if ((videoId || isGetTranscriptXhr) && typeof this.addEventListener === "function") {
            var self = this;
            this.addEventListener("load", function () {
              try {
                var text = decodeResponseText(self);
                if (isGetTranscriptXhr) {
                  recordTranscriptBody(text, self.__doomfilterUrl);
                } else {
                  recordBody(videoId, self.__doomfilterUrl, text);
                }
              } catch (error) {
                /* ignore */
              }
            });
          }
        } catch (error) {
          /* ignore */
        }
        return originalOpen.apply(this, arguments);
      };
    }
  } catch (error) {
    /* ignore */
  }

  // Re-sweep on SPA navigation signals so late player requests are captured.
  try {
    ["yt-navigate-finish", "popstate"].forEach(function (eventName) {
      window.addEventListener(eventName, function () {
        sweepEntries();
      }, true);
    });
  } catch (error) {
    /* ignore */
  }
})();
