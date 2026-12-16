<script setup>
import { computed, nextTick, ref } from "vue";
import Composer from "./components/Composer.vue";
import Answer from "./components/Answer.vue";

const TITLE = "ច្បាប់ចរាចរណ៍ផ្លូវគោក";
const EXAMPLES = [
  "តើភ្លើងសញ្ញាចរាចរណ៍ពណ៌ក្រហមមានន័យយ៉ាងដូចម្តេច?",
  "តើអ្នកបើកបរត្រូវធ្វើអ្វីនៅពេលជិតដល់ផ្លូវរថភ្លើង?",
];

// Each question is answered on its own: the API does not receive earlier messages.
const turns = ref([]);
const draft = ref("");
const busy = computed(() => turns.value.some((t) => t.pending));
const chatting = computed(() => turns.value.length > 0);
const suggestions = computed(() => EXAMPLES.filter((q) => !turns.value.some((t) => t.question === q)));
let nextId = 0;
const dock = ref(null);

// Slide the input from where it was to where the new layout puts it.
async function slideDock(change) {
  const from = dock.value.getBoundingClientRect().top;
  change();
  await nextTick();
  if (matchMedia("(prefers-reduced-motion: reduce)").matches) return;
  const offset = from - dock.value.getBoundingClientRect().top;
  if (offset) {
    dock.value.animate([{ transform: `translateY(${offset}px)` }, { transform: "none" }],
      { duration: 450, easing: "cubic-bezier(.2,.8,.2,1)" });
  }
}

const scrollTo = (id) =>
  nextTick(() => document.getElementById(`turn-${id}`)?.scrollIntoView({ behavior: "smooth", block: "start" }));

async function ask(text) {
  const question = text.trim();
  if (!question || busy.value) return;
  draft.value = "";
  const id = nextId++;
  await slideDock(() => turns.value.push({ id, question, pending: true, data: null, failed: false }));
  const turn = turns.value.at(-1);
  scrollTo(id);
  try {
    const res = await fetch("/api/ask", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ question }),
    });
    if (!res.ok) throw new Error(res.status);
    turn.data = await res.json();
  } catch {
    turn.failed = true;
  } finally {
    turn.pending = false;
    if (turns.value.includes(turn)) scrollTo(id);
  }
}

function newChat() {
  window.scrollTo(0, 0);
  slideDock(() => {
    turns.value = [];
    draft.value = "";
  });
}
</script>

<template>
  <div class="app" :class="{ empty: !chatting }">
    <header v-if="chatting" class="topbar">
      <div class="wrap">
        <h1>{{ TITLE }}</h1>
        <button type="button" class="new-chat" @click="newChat">+ សួរថ្មី</button>
      </div>
    </header>

    <main class="wrap">
      <div v-if="!chatting" class="hero">
        <h1>{{ TITLE }}</h1>
        <p>សួរសំណួរ ទទួលបានចម្លើយងាយយល់ ពីអត្ថបទច្បាប់ផ្ទាល់</p>
      </div>

      <div v-else class="thread" aria-live="polite">
        <div v-for="t in turns" :id="`turn-${t.id}`" :key="t.id" class="turn">
          <div class="question">{{ t.question }}</div>
          <Answer :turn="t" />
        </div>
      </div>

      <!-- Suggestions sit below the input on the start screen, above it during a chat (see .dock in style.css). -->
      <div ref="dock" class="dock">
        <Composer v-model="draft" :busy="busy" @send="ask" />
        <div v-if="suggestions.length" class="chips" aria-label="សំណួរគំរូ">
          <button v-for="q in suggestions" :key="q" type="button" class="chip" :disabled="busy" @click="ask(q)">{{ q }}</button>
        </div>
      </div>
    </main>
  </div>
</template>
