const copyButton = document.querySelector("#copy-endpoint");
const endpoint = document.querySelector("#mcp-url");
const feedback = document.querySelector("#copy-feedback");

copyButton.hidden = false;
copyButton.addEventListener("click", async () => {
  try {
    await navigator.clipboard.writeText(endpoint.value);
    feedback.textContent = "URL をコピーしました。";
  } catch {
    endpoint.focus();
    endpoint.select();
    feedback.textContent = "選択した URL をコピーしてください。";
  }
});

window.addEventListener("pageshow", async () => {
  const grid = document.querySelector("#model-list");
  if (!grid) return;

  const template = document.querySelector("#model-card");
  const count = document.querySelector("#model-count");
  const status = document.querySelector("#model-status");
  const numberFormat = new Intl.NumberFormat("ja-JP");
  const labels = { text: "テキスト", image: "画像", audio: "音声", video: "動画" };
  status.textContent = "モデル一覧を取得しています。";

  try {
    const response = await fetch("/models.json", { cache: "no-store" });
    if (!response.ok) throw new Error("Model catalog request failed");

    const { models } = await response.json();
    const cards = models.map((model) => {
      const card = template.content.firstElementChild.cloneNode(true);
      card.classList.toggle("model-media", model.modalities.some((type) => type !== "text"));
      card.querySelector("code").textContent = model.id;
      card.querySelector(".model-top span").textContent = model.modalities.map((type) => labels[type] ?? type).join("・");
      card.querySelector("h3").textContent = model.name;
      card.querySelector("p").textContent = `最大 ${numberFormat.format(model.max_tokens)} トークン`;
      card.querySelector("strong").textContent = numberFormat.format(model.dimension);
      return card;
    });
    grid.replaceChildren(...cards);
    count.textContent = String(models.length).padStart(2, "0");
    status.textContent = models.length ? "" : "現在利用可能なモデルはありません。";
  } catch {
    grid.replaceChildren();
    count.textContent = "—";
    status.textContent = "モデル一覧を取得できませんでした。ページを再読み込みしてください。";
  }
});
