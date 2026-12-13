"use strict";

const gallery = new Map();
const textForm = document.querySelector("#text-form");
const imageForm = document.querySelector("#image-form");

function node(tag, text, className) {
  const item = document.createElement(tag);
  if (text !== undefined) item.textContent = text;
  if (className) item.className = className;
  return item;
}

function photo(source, caption) {
  const image = node("img");
  image.src = source;
  image.alt = caption;
  return image;
}

function score(value) {
  return value.toFixed(4);
}

function textColumn(key, query, ranking) {
  const section = node("section");
  const heading = node("h2", undefined, "results-heading");
  heading.append(node("span", key, "tag " + key.toLowerCase()), document.createTextNode(" " + query));
  section.append(heading);
  for (const item of ranking) {
    const record = gallery.get(item.id);
    const card = node("article", undefined, "result-card");
    const title = node("div");
    title.append(node("div", `#${item.rank} · 图 ${item.id} · ${score(item.score)}`, "score"),
      node("h3", record.headline));
    const details = node("details", undefined, "caption");
    details.append(node("summary", "查看图注"), node("p", record.caption));
    title.append(details);
    card.append(photo(record.image, record.headline), title);
    section.append(card);
  }
  return section;
}

function renderText(output, result, input) {
  const comparison = node("div", undefined, "comparison");
  comparison.append(textColumn("A", input.a, result.a), textColumn("B", input.b, result.b));
  const heading = node("h2", "全部候选的排名变化", "results-heading");
  const wrapper = node("div", undefined, "table-wrap");
  const table = node("table");
  const header = table.createTHead().insertRow();
  for (const label of ["图片", "A 排名", "B 排名", "名次变化", "A 分数", "B 分数"]) {
    const cell = node("th", label);
    cell.scope = "col";
    header.append(cell);
  }
  const body = table.createTBody();
  for (const entry of result.changes) {
    const movement = entry.rank_a - entry.rank_b;
    const delta = movement > 0 ? `↑ ${movement}` : movement < 0 ? `↓ ${-movement}` : "—";
    const row = body.insertRow();
    for (const value of [`图 ${entry.id}`, entry.rank_a, entry.rank_b, delta,
                         score(entry.score_a), score(entry.score_b)]) {
      row.append(node("td", value));
    }
  }
  wrapper.append(table);
  output.replaceChildren(comparison, heading, wrapper);
}

function renderImage(output, result) {
  const columns = node("div", undefined, "image-comparison");
  for (const variant of result.variants) {
    const section = node("section", undefined, "variant");
    const pair = variant.original_pair;
    section.append(node("h2", variant.name, "results-heading"), photo(variant.preview, variant.name),
      node("p", `对应原文 · 第 ${pair.rank} 名 · ${score(pair.score)}`, "score"));
    const list = node("ol");
    for (const item of variant.top) {
      const record = gallery.get(item.id);
      const li = node("li");
      li.append(node("span", `${score(item.score)} · `, "score"), document.createTextNode(record.headline));
      const details = node("details", undefined, "caption");
      details.append(node("summary", "查看图注"), node("p", record.caption));
      li.append(details);
      list.append(li);
    }
    section.append(list);
    columns.append(section);
  }
  output.replaceChildren(columns);
}

async function run(form, mode) {
  const status = document.querySelector(`#${mode}-status`);
  const output = document.querySelector(`#${mode}-output`);
  const button = form.querySelector("button[type=submit]");
  const values = Object.fromEntries(new FormData(form));
  values.top_k = Number(values.top_k);
  if (mode === "image") values.id = Number(values.id);
  if (mode === "text") {
    values.a = values.a.trim();
    values.b = values.b.trim();
  }
  button.disabled = true;
  output.replaceChildren();
  status.textContent = "正在计算相似度…";
  try {
    const response = await fetch(`/api/compare-${mode}`, {
      method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify(values)
    });
    const result = await response.json();
    if (!response.ok) throw new Error(result.error || "查询失败。");
    if (mode === "text") {
      renderText(output, result, values);
      status.textContent = `Top-${values.top_k} 重合 ${result.overlap} 张 · 第一、二名分差 A ${score(result.margins[0])} / B ${score(result.margins[1])} · ${result.elapsed_ms} ms`;
    } else {
      renderImage(output, result);
      status.textContent = `图库第 ${values.id} 张 · 三种输入各比较 ${gallery.size} 条文本 · ${result.elapsed_ms} ms`;
    }
  } catch (error) {
    status.textContent = `查询失败：${error.message}`;
  } finally {
    button.disabled = false;
  }
}

for (const button of document.querySelectorAll("[data-mode]")) {
  button.addEventListener("click", () => {
    for (const tab of document.querySelectorAll("[data-mode]")) {
      const active = tab === button;
      tab.setAttribute("aria-pressed", active);
      document.querySelector(`#${tab.dataset.mode}-panel`).hidden = !active;
    }
  });
}

async function loadGallery() {
  const forms = [[textForm, "text"], [imageForm, "image"]];
  for (const [form] of forms) form.querySelector("button[type=submit]").disabled = true;
  try {
    const response = await fetch("/api/gallery");
    if (!response.ok) throw new Error("无法读取图库。");
    const select = document.querySelector("#gallery-select");
    for (const record of await response.json()) {
      gallery.set(record.id, record);
      const option = node("option", `图 ${record.id} · ${record.headline}`);
      option.value = record.id;
      select.append(option);
    }
    select.value = "7";
    for (const [form, mode] of forms) {
      form.querySelector("button[type=submit]").disabled = false;
      form.addEventListener("submit", event => {
        event.preventDefault();
        run(form, mode);
      });
    }
    await run(textForm, "text");
  } catch (error) {
    for (const [, mode] of forms) document.querySelector(`#${mode}-status`).textContent = error.message;
  }
}

loadGallery();
