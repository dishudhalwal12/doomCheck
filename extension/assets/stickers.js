/*
 * DoomFilter sticker badges.
 * Four self-contained inline SVG stickers with a dark MCU/Doomsday meme-badge
 * look. content.js parses these strings with DOMParser and imports the resulting
 * <svg> node into the overlay (no innerHTML / Trusted Types sinks involved).
 */
(function (global) {
  "use strict";

  var TONY_DONT_LIE = [
    '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 260 76" role="img" aria-label="Tony Don\'t Lie sticker: armored mask icon and the words Don\'t Lie">',
    '<rect x="2" y="2" width="256" height="72" rx="18" fill="#131318" stroke="#E11D48" stroke-width="3"/>',
    '<path d="M22 8.5H238" stroke="#F5F5F7" stroke-opacity="0.14" stroke-width="2" stroke-linecap="round"/>',
    '<rect x="11" y="12" width="54" height="52" rx="14" fill="#0B0B0D" stroke="#F5F5F7" stroke-opacity="0.16" stroke-width="1.5"/>',
    // Armored helmet shell
    '<path d="M38 15.5C27.2 15.5 21.6 22.6 21.6 33.2L22.4 43.4C23.4 51.6 29.2 57.8 38 59.4C46.8 57.8 52.6 51.6 53.6 43.4L54.4 33.2C54.4 22.6 48.8 15.5 38 15.5Z" fill="#E11D48" stroke="#F5F5F7" stroke-width="2.2" stroke-linejoin="round"/>',
    // Faceplate
    '<path d="M38 20.6C31 20.6 27 25.6 27 33.4L27.9 42.4C28.7 48.2 32.6 52.3 38 53.6C43.4 52.3 47.3 48.2 48.1 42.4L49 33.4C49 25.6 45 20.6 38 20.6Z" fill="#F5F5F7"/>',
    // Angry eye slits
    '<path d="M30.2 35.4L36.1 36.6L35.5 38.8L30.7 37.9Z" fill="#0B0B0D"/>',
    '<path d="M45.8 35.4L39.9 36.6L40.5 38.8L45.3 37.9Z" fill="#0B0B0D"/>',
    // Mouth vents
    '<path d="M32.8 45.7H43.2" stroke="#0B0B0D" stroke-width="2" stroke-linecap="round"/>',
    '<path d="M35.2 49.3H40.8" stroke="#0B0B0D" stroke-width="1.6" stroke-linecap="round" stroke-opacity="0.65"/>',
    // Crimson brow ridge
    '<path d="M26 29.4C28.4 25.5 32.4 23.2 38 23.2C43.6 23.2 47.6 25.5 50 29.4" fill="none" stroke="#E11D48" stroke-width="1.8" stroke-linecap="round"/>',
    '<text x="78" y="39" fill="#F5F5F7" font-family="Arial Black, Arial, Helvetica, sans-serif" font-size="23" font-weight="900" letter-spacing="0.4" textLength="126" lengthAdjust="spacingAndGlyphs">DON\'T LIE</text>',
    '<text x="79" y="55" fill="#E11D48" font-family="Arial, Helvetica, sans-serif" font-size="8.2" font-weight="700" letter-spacing="1.45">ARMORED FACT CHECK</text>',
    "</svg>"
  ].join("");

  var HULK_NO_CAP = [
    '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 260 76" role="img" aria-label="Hulk No Cap sticker: bold fist icon and the words No More Cap">',
    '<rect x="2" y="2" width="256" height="72" rx="18" fill="#131318" stroke="#E11D48" stroke-width="3"/>',
    '<path d="M22 8.5H238" stroke="#F5F5F7" stroke-opacity="0.14" stroke-width="2" stroke-linecap="round"/>',
    '<rect x="11" y="12" width="54" height="52" rx="14" fill="#0B0B0D" stroke="#F5F5F7" stroke-opacity="0.16" stroke-width="1.5"/>',
    // Impact marks
    '<path d="M17.5 27.5L21 29.5M16.5 38L20.5 38M17.5 48.5L21 46.5" stroke="#E11D48" stroke-width="2.2" stroke-linecap="round"/>',
    // Four fingers
    '<rect x="24.5" y="25" width="7.2" height="23" rx="3.6" fill="#E11D48" stroke="#F5F5F7" stroke-width="1.8"/>',
    '<rect x="31.7" y="20.5" width="7.2" height="27.5" rx="3.6" fill="#E11D48" stroke="#F5F5F7" stroke-width="1.8"/>',
    '<rect x="38.9" y="21.5" width="7.2" height="26.5" rx="3.6" fill="#E11D48" stroke="#F5F5F7" stroke-width="1.8"/>',
    '<rect x="46.1" y="25" width="7.2" height="23" rx="3.6" fill="#E11D48" stroke="#F5F5F7" stroke-width="1.8"/>',
    // Palm / clenched hand
    '<path d="M26.5 40.5C26.5 37.8 28.5 36.5 31 36.5H48.8C51.3 36.5 53.2 38.2 53.2 40.8V47.5C53.2 53.3 49.3 57.5 43.5 57.5H35.5C29.8 57.5 26.5 53.5 26.5 48.2Z" fill="#E11D48" stroke="#F5F5F7" stroke-width="2" stroke-linejoin="round"/>',
    // Thumb across the palm
    '<path d="M26.8 42.2C23.7 42.2 21.6 44.8 22.3 47.8C23.1 51.4 28.3 54 37 54.2C39.1 54.2 40.4 52.3 39.4 50.5C38.5 48.9 34.5 47.1 31.2 45.3C29.7 44.5 28.2 42.2 26.8 42.2Z" fill="#E11D48" stroke="#F5F5F7" stroke-width="2" stroke-linejoin="round"/>',
    '<text x="78" y="39" fill="#F5F5F7" font-family="Arial Black, Arial, Helvetica, sans-serif" font-size="21" font-weight="900" letter-spacing="0.2" textLength="158" lengthAdjust="spacingAndGlyphs">NO MORE CAP</text>',
    '<text x="79" y="55" fill="#E11D48" font-family="Arial, Helvetica, sans-serif" font-size="8.2" font-weight="700" letter-spacing="1.4">HULK SAYS NO CAP</text>',
    "</svg>"
  ].join("");

  var DOOM_CONTEXT = [
    '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 260 76" role="img" aria-label="Doom Context sticker: hooded iron mask icon and the words Out of Context">',
    '<rect x="2" y="2" width="256" height="72" rx="18" fill="#131318" stroke="#E11D48" stroke-width="3"/>',
    '<path d="M22 8.5H238" stroke="#F5F5F7" stroke-opacity="0.14" stroke-width="2" stroke-linecap="round"/>',
    '<rect x="11" y="12" width="54" height="52" rx="14" fill="#0B0B0D" stroke="#F5F5F7" stroke-opacity="0.16" stroke-width="1.5"/>',
    // Hood
    '<path d="M38 13.5C26.2 13.5 18.8 22.2 18.8 33.8C18.8 42.2 22.4 48.9 26.6 54.2L30.2 60H45.8L49.4 54.2C53.6 48.9 57.2 42.2 57.2 33.8C57.2 22.2 49.8 13.5 38 13.5Z" fill="#26262E" stroke="#F5F5F7" stroke-width="2.2" stroke-linejoin="round"/>',
    // Hood opening with crimson lining
    '<path d="M38 18.8C29.2 18.8 24 25.3 24 34.4C24 41.1 26.9 46.4 30.2 50.4L33 53.8H43L45.8 50.4C49.1 46.4 52 41.1 52 34.4C52 25.3 46.8 18.8 38 18.8Z" fill="#0B0B0D" stroke="#E11D48" stroke-width="1.7" stroke-linejoin="round"/>',
    // Hood rivets
    '<circle cx="22.4" cy="33.4" r="1.35" fill="#E11D48"/>',
    '<circle cx="53.6" cy="33.4" r="1.35" fill="#E11D48"/>',
    // Iron mask
    '<path d="M38 23.2C32.3 23.2 29.2 27 29.2 33.6L30.1 42.7C31 47.7 34 51.4 38 52.6C42 51.4 45 47.7 45.9 42.7L46.8 33.6C46.8 27 43.7 23.2 38 23.2Z" fill="#D4D4D8" stroke="#F5F5F7" stroke-width="1.6" stroke-linejoin="round"/>',
    // Eye holes
    '<path d="M31.7 34.5L36.4 35.7L36.1 37.8L32 37.1Z" fill="#0B0B0D"/>',
    '<path d="M44.3 34.5L39.6 35.7L39.9 37.8L44 37.1Z" fill="#0B0B0D"/>',
    // Mask grille
    '<path d="M34.4 43.4H41.6M35.4 46.6H40.6M36.6 49.5H39.4" fill="none" stroke="#0B0B0D" stroke-width="1.4" stroke-linecap="round"/>',
    '<text x="78" y="39" fill="#F5F5F7" font-family="Arial Black, Arial, Helvetica, sans-serif" font-size="20" font-weight="900" letter-spacing="0.2" textLength="166" lengthAdjust="spacingAndGlyphs">OUT OF CONTEXT</text>',
    '<text x="79" y="55" fill="#E11D48" font-family="Arial, Helvetica, sans-serif" font-size="8.2" font-weight="700" letter-spacing="1.35">CONTEXT IS EVERYTHING</text>',
    "</svg>"
  ].join("");

  var VERIFIED_SHIELD = [
    '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 260 76" role="img" aria-label="Verified Shield sticker: emerald shield with a check mark and the words Facts Checked">',
    '<rect x="2" y="2" width="256" height="72" rx="18" fill="#131318" stroke="#10B981" stroke-width="3"/>',
    '<path d="M22 8.5H238" stroke="#F5F5F7" stroke-opacity="0.14" stroke-width="2" stroke-linecap="round"/>',
    '<rect x="11" y="12" width="54" height="52" rx="14" fill="#0B0B0D" stroke="#F5F5F7" stroke-opacity="0.16" stroke-width="1.5"/>',
    // Shield silhouette
    '<path d="M38 13L56.6 19.8C56.6 34.2 50.8 47.8 38 59.5C25.2 47.8 19.4 34.2 19.4 19.8Z" fill="#10B981" stroke="#F5F5F7" stroke-width="2.4" stroke-linejoin="round"/>',
    // Inner shield line
    '<path d="M38 19.6L50.6 24.4C50.4 35.2 46 45.4 38 53.8C30 45.4 25.6 35.2 25.4 24.4Z" fill="none" stroke="#0B0B0D" stroke-opacity="0.34" stroke-width="1.7" stroke-linejoin="round"/>',
    // Check mark
    '<path d="M29.6 36.2L35.6 42.4L47.6 28.8" fill="none" stroke="#0B0B0D" stroke-width="4.6" stroke-linecap="round" stroke-linejoin="round"/>',
    '<text x="78" y="39" fill="#F5F5F7" font-family="Arial Black, Arial, Helvetica, sans-serif" font-size="21" font-weight="900" letter-spacing="0.2" textLength="166" lengthAdjust="spacingAndGlyphs">FACTS CHECKED</text>',
    '<text x="79" y="55" fill="#10B981" font-family="Arial, Helvetica, sans-serif" font-size="8.2" font-weight="700" letter-spacing="1.45">SOURCE-BACKED</text>',
    "</svg>"
  ].join("");

  var STICKER_SVGS = {
    TONY_DONT_LIE: TONY_DONT_LIE,
    HULK_NO_CAP: HULK_NO_CAP,
    DOOM_CONTEXT: DOOM_CONTEXT,
    VERIFIED_SHIELD: VERIFIED_SHIELD
  };

  var STICKER_LABELS = {
    TONY_DONT_LIE: "DON'T LIE",
    HULK_NO_CAP: "NO MORE CAP",
    DOOM_CONTEXT: "OUT OF CONTEXT",
    VERIFIED_SHIELD: "FACTS CHECKED"
  };

  global.DoomFilterStickers = Object.freeze({
    names: Object.freeze(Object.keys(STICKER_SVGS)),
    labels: Object.freeze(STICKER_LABELS),
    has: function (name) {
      return Object.prototype.hasOwnProperty.call(STICKER_SVGS, name);
    },
    get: function (name) {
      return Object.prototype.hasOwnProperty.call(STICKER_SVGS, name)
        ? STICKER_SVGS[name]
        : STICKER_SVGS.DOOM_CONTEXT;
    }
  });
})(typeof globalThis !== "undefined" ? globalThis : window);
