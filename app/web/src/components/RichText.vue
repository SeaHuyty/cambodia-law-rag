<script setup>
import { computed } from "vue";
import { CITE, toInt } from "../citations";

const props = defineProps({ text: { type: String, required: true } });
defineEmits(["cite"]);

// Split a line into plain, **bold** and citation parts. No v-html, so model output can't inject markup.
function parts(line) {
  return line.split(/(\*\*[^*]+\*\*)/).flatMap((chunk) => {
    const bold = chunk.startsWith("**") && chunk.endsWith("**") && chunk.length > 4;
    const t = bold ? chunk.slice(2, -2) : chunk;
    const out = [];
    let last = 0;
    for (const m of t.matchAll(CITE)) {
      out.push({ text: t.slice(last, m.index), bold }, { text: m[0], cite: toInt(m[1]) });
      last = m.index + m[0].length;
    }
    out.push({ text: t.slice(last), bold });
    return out.filter((p) => p.text);
  });
}

// Minimal markdown: paragraphs, "-/*" bullets, "1." lists.
const blocks = computed(() => {
  const out = [];
  let list = null;
  for (const raw of props.text.split("\n")) {
    const line = raw.trim();
    const li = line.match(/^([-*•]|\d+[.)])\s+(.*)$/);
    if (!li) {
      list = null;
      if (line) out.push({ tag: "p", lines: [parts(line)] });
      continue;
    }
    const tag = /\d/.test(li[1]) ? "ol" : "ul";
    if (list?.tag !== tag) out.push((list = { tag, lines: [] }));
    list.lines.push(parts(li[2]));
  }
  return out;
});
</script>

<template>
  <div class="prose">
    <component :is="b.tag" v-for="(b, i) in blocks" :key="i">
      <component :is="b.tag === 'p' ? 'span' : 'li'" v-for="(line, j) in b.lines" :key="j">
        <template v-for="(p, k) in line" :key="k">
          <button v-if="p.cite != null" type="button" class="cite" @click="$emit('cite', p.cite)">{{ p.text }}</button>
          <strong v-else-if="p.bold">{{ p.text }}</strong>
          <template v-else>{{ p.text }}</template>
        </template>
      </component>
    </component>
  </div>
</template>
