<script setup>
import { ref } from "vue";
import RichText from "./RichText.vue";
import Sources from "./Sources.vue";

const props = defineProps({ turn: { type: Object, required: true } });
const sources = ref(null);
const copyLabel = ref("ចម្លង");

async function copy(e) {
  try {
    await navigator.clipboard.writeText(e.target.closest(".answer").querySelector(".prose").innerText);
    copyLabel.value = "បានចម្លង ✓";
  } catch {
    copyLabel.value = "ចម្លងមិនបាន";
  }
  setTimeout(() => (copyLabel.value = "ចម្លង"), 1500);
}
</script>

<template>
  <div class="answer">
    <div v-if="turn.pending" class="loading" aria-busy="true">
      <div class="skel w80"></div><div class="skel w100"></div><div class="skel w60"></div>
    </div>

    <div v-else-if="turn.failed" class="error" role="alert">មានបញ្ហា សូមព្យាយាមម្តងទៀត។</div>

    <template v-else>
      <div v-if="turn.data.answer" class="bubble" :class="{ refused: turn.data.refused }">
        <RichText :text="turn.data.answer" @cite="(n) => sources?.open(n)" />
        <template v-if="!turn.data.refused">
          <p class="note">ចម្លើយនេះបង្កើតដោយ AI ពីអត្ថបទច្បាប់ដែលបានរកឃើញប៉ុណ្ណោះ។ សូមផ្ទៀងផ្ទាត់ជាមួយប្រភពខាងក្រោម។</p>
          <button type="button" class="ghost" @click="copy">{{ copyLabel }}</button>
        </template>
      </div>
      <div v-else class="error" role="alert">មិនអាចបង្កើតចម្លើយបានទេ ប៉ុន្តែនេះជាមាត្រាដែលពាក់ព័ន្ធ។</div>

      <!-- A refusal means the retrieved articles weren't relevant, so don't present them as sources. -->
      <Sources v-if="!turn.data.refused && turn.data.sources.length" ref="sources"
        :sources="turn.data.sources" :answer="turn.data.answer || ''" />
    </template>
  </div>
</template>
