package com.doomcheck.mobile

import android.content.Intent
import android.content.pm.ActivityInfo
import android.os.Bundle
import android.webkit.JavascriptInterface
import android.webkit.WebView
import androidx.activity.enableEdgeToEdge

class MainActivity : TauriActivity() {
  private var wryWebView: WebView? = null

  inner class DoomBridge {
    @JavascriptInterface
    fun setScreenOrientation(value: String) {
      runOnUiThread {
        requestedOrientation = when (value) {
          "landscape" -> ActivityInfo.SCREEN_ORIENTATION_LANDSCAPE
          "portrait" -> ActivityInfo.SCREEN_ORIENTATION_PORTRAIT
          else -> ActivityInfo.SCREEN_ORIENTATION_UNSPECIFIED
        }
      }
    }
  }

  override fun onWebViewCreate(webView: WebView) {
    wryWebView = webView
    webView.addJavascriptInterface(DoomBridge(), "DoomCheckBridge")
  }

  override fun onCreate(savedInstanceState: Bundle?) {
    enableEdgeToEdge()
    super.onCreate(savedInstanceState)
    handleShareIntent(intent)
  }

  override fun onNewIntent(intent: Intent) {
    super.onNewIntent(intent)
    setIntent(intent)
    handleShareIntent(intent)
  }

  private fun handleShareIntent(intent: Intent?) {
    if (intent?.action != Intent.ACTION_SEND) return
    val text = intent.getStringExtra(Intent.EXTRA_TEXT) ?: return
    val url = extractFirstUrl(text) ?: return
    getSharedPreferences("doomcheck", MODE_PRIVATE)
      .edit()
      .putString("pending_shared_url", url)
      .apply()
    dispatchSharedUrl(url)
  }

  private fun dispatchSharedUrl(url: String) {
    val json = org.json.JSONObject.quote(url)
    val js =
      "window.__doomcheckPendingSharedUrl = $json; " +
        "window.dispatchEvent(new CustomEvent('doomcheck-shared-url', {detail: $json}));"
    runOnUiThread {
      wryWebView?.evaluateJavascript(js) { _ -> }
      // WebView may still be loading on cold start: replay once mounted.
      wryWebView?.postDelayed({ wryWebView?.evaluateJavascript(js) { _ -> } }, 700)
    }
  }

  private fun extractFirstUrl(text: String): String? {
    val http = text.indexOf("http://")
    val https = text.indexOf("https://")
    val start = when {
      http >= 0 && https >= 0 -> minOf(http, https)
      http >= 0 -> http
      https >= 0 -> https
      else -> return null
    }
    var end = text.length
    for (i in start until text.length) {
      val c = text[i]
      if (c.isWhitespace() || c == '"' || c == '\'' || c == '<' || c == '>') {
        end = i
        break
      }
    }
    val url = text.substring(start, end).trim()
    return if (url.length > 8) url else null
  }
}
