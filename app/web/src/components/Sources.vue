<script setup>
import { computed, nextTick, ref } from "vue";
import { CITE, toInt, articleNumber } from "../citations";
import { formatLawText } from "../lawText";

const props = defineProps({ sources: { type: Array, required: true }, answer: { type: String, default: "" } });
const dialog = ref(null);

const cited = computed(() => new Set([...props.answer.matchAll(CITE)].map((m) => toInt(m[1]))));
// Cited articles first.
const sorted = computed(() =>
  [...props.sources].sort((a, b) => cited.value.has(articleNumber(b)) - cited.value.has(articleNumber(a))));

// Open the popup; with an article number, jump to that article.
async function open(n) {
  dialog.value.showModal();
  await nextTick();
  const el = dialog.value.querySelector(`[data-article="${n}"]`) || dialog.value.querySelector("details");
  el.open = true;
  el.scrollIntoView({ block: "start" });
}

defineExpose({ open });
</script>

<template>
  <button type="button" class="sources-btn" aria-haspopup="dialog" @click="open()">
    <span>ប្រភព <span class="count">({{ sources.length }})</span></span>
    <span class="action">មើលអត្ថបទដើម ›</span>
  </button>

  <!-- A click on the dialog element itself is a click on the backdrop. -->
  <dialog ref="dialog" class="modal" aria-label="ប្រភព" @click.self="dialog.close()">
    <div class="modal-head">
      <h2>ប្រភព <span class="count">({{ sources.length }})</span></h2>
      <button type="button" class="ghost" aria-label="បិទ" @click="dialog.close()">✕</button>
    </div>
    <div class="modal-body">
      <details v-for="s in sorted" :key="s.id" class="source" :data-article="articleNumber(s)">
        <summary>
          {{ articleNumber(s) != null ? `មាត្រា ${articleNumber(s)}` : s.id }}
          <template v-if="s.metadata?.article_title"> · {{ s.metadata.article_title }}</template>
          <span v-if="cited.has(articleNumber(s))" class="badge">ដកស្រង់</span>
          <span class="score">{{ Math.round(s.score * 100) }}%</span>
        </summary>
        <p><template v-for="(part, i) in formatLawText(s.text)" :key="i"><strong v-if="part.bold">{{ part.text }}</strong><template v-else>{{ part.text }}</template></template></p>
      </details>
    </div>
  </dialog>
</template>
