import UIKit
import Social

/// DoomCheck Share Extension: appears in the iOS Share Sheet for
/// YouTube / Instagram / X. Extracts the first shared URL and forwards
/// it to the host app via the doomcheck:// deep link, which the Tauri
/// deep-link plugin (and the app's shared-URL intake) turn into an
/// instant full-screen fact-check.
final class ShareViewController: SLComposeServiceViewController {
  override func viewDidLoad() {
    super.viewDidLoad()
    title = "DoomCheck"
    // Let the system drive: we complete as soon as forwarding is done.
    extractSharedText { text in
      if let url = Self.firstURL(in: text) {
        self.openHostApp(with: url)
      }
      self.extensionContext?.completeRequest(returningItems: nil, completionHandler: nil)
    }
  }

  override func isContentValid() -> Bool {
    return true
  }

  private func extractSharedText(completion: @escaping (String) -> Void) {
    guard let items = extensionContext?.inputItems as? [NSExtensionItem] else {
      completion("")
      return
    }
    var remaining = items.count
    var collected = ""
    if remaining == 0 {
      completion("")
      return
    }
    for item in items {
      guard let providers = item.attachments else {
        remaining -= 1
        if remaining == 0 { completion(collected) }
        continue
      }
      for provider in providers {
        let types: [String] = [
          "public.url",
          "public.plain-text",
          "public.text",
          "com.apple.message.URL",
        ]
        let matched = types.first { provider.hasItemConformingToTypeIdentifier($0) }
        guard let typeId = matched else { continue }
        provider.loadItem(forTypeIdentifier: typeId, options: nil) { value, _ in
          if let url = value as? URL {
            collected += url.absoluteString + "\n"
          } else if let text = value as? String {
            collected += text + "\n"
          } else if let data = value as? Data, let text = String(data: data, encoding: .utf8) {
            collected += text + "\n"
          }
          remaining -= 1
          if remaining == 0 {
            completion(collected)
          }
        }
      }
      if providers.isEmpty {
        remaining -= 1
        if remaining == 0 { completion(collected) }
      }
    }
  }

  private func openHostApp(with url: String) {
    guard
      let encoded = url.addingPercentEncoding(withAllowedCharacters: .urlQueryAllowed),
      let target = URL(string: "doomcheck://share?url=" + encoded)
    else { return }
    var responder: UIResponder? = self
    while let current = responder {
      if current.responds(to: Selector(("openURL:"))) {
        current.perform(Selector(("openURL:")), with: target)
        return
      }
      responder = current.next
    }
  }

  static func firstURL(in text: String) -> String? {
    guard let range = text.range(of: "http://") ?? text.range(of: "https://") else {
      return nil
    }
    let tail = text[range.lowerBound...]
    let end = tail.firstIndex(where: { $0.isWhitespace || $0 == "\"" || $0 == "'" || $0 == "<" || $0 == ">" }) ?? tail.endIndex
    let candidate = String(tail[..<end])
    return candidate.count > 8 ? candidate : nil
  }
}
