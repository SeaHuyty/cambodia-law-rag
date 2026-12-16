// The law text only uses "* " bullets and **bold**. Line breaks and numbering are left as written.
export function formatLawText(text) {
  return text
    .replace(/^([ \t]*)\*[ \t]+/gm, "$1• ")
    .split(/\*\*([^*]+)\*\*/) // odd indexes are the bold parts
    .map((t, i) => ({ text: t.replaceAll("**", ""), bold: i % 2 === 1 })); // drop unpaired marks
}
