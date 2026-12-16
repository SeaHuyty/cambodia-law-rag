<script setup>
import { onMounted, ref } from "vue";

const draft = defineModel({ type: String, required: true });
const props = defineProps({ busy: Boolean });
const emit = defineEmits(["send"]);
const box = ref(null);

onMounted(() => box.value.focus());

function send() {
  if (!props.busy) emit("send", draft.value);
}

function onKeydown(e) {
  if (e.key === "Enter" && !e.shiftKey && !e.isComposing) {
    e.preventDefault();
    send();
  }
}
</script>

<template>
  <form class="composer" @submit.prevent="send">
    <textarea ref="box" v-model="draft" rows="2" maxlength="1000" required aria-label="សំណួរ"
      placeholder="វាយសំណួររបស់អ្នកនៅទីនេះ..." @keydown="onKeydown"></textarea>
    <div class="row">
      <span class="hint">Enter ដើម្បីសួរ · Shift+Enter ដើម្បីចុះបន្ទាត់</span>
      <button class="send" type="submit" :disabled="busy || !draft.trim()">សួរ</button>
    </div>
  </form>
</template>
