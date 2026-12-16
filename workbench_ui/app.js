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

const $ = selector => document.querySelector(selector);
const searchForm = $("#search-form");
const weight = $("#weight");
const query = $("#query");
const drawer = $("#drawer");
const drawerBody = $("#drawer-body");
let reference = 3;
let lastSearch;
let mixedWeight = Number(weight.value);

const reducedMotion = matchMedia("(prefers-reduced-motion: reduce)");
function moveIndicator() {
  const selected = $('nav > button[aria-pressed=true]') || $("#more");
  $("#indicator").style.width = selected.offsetWidth + "px";
  $("#indicator").style.transform = "translateX(" + selected.offsetLeft + "px)";
}

function enterResults(container) {
  if (reducedMotion.matches || !container.offsetWidth) return;
  const items = [...container.children].filter(item => item.getBoundingClientRect().top < innerHeight + 100);
  if (!items.length || !window.Motion) return;
  Motion.animate(items, {
    opacity: [0, 1], transform: ["translateY(18px) scale(.987)", "none"]
  }, {duration: .48, delay: Motion.stagger(.045), ease: [.2,.72,.18,1]});
}

// Keep each photo in view while the grid reflows between densities.
const layoutButtons = document.querySelectorAll(".layout button");
layoutButtons.forEach((button, i) => {
  button.onclick = () => {
    if (button.getAttribute("aria-pressed") === "true") return;
    const grid = $("#find-output");
    const images = [...grid.querySelectorAll(".tile-visual")];
    const before = images.map(image => image.getBoundingClientRect());
    grid.classList.toggle("compact", i === 1);
    layoutButtons.forEach(option => option.setAttribute("aria-pressed", option === button));
    if (reducedMotion.matches || !window.Motion) return;
    const after = images.map(image => image.getBoundingClientRect());
    images.forEach((image, j) => {
      const a = before[j], b = after[j];
      if (Math.min(a.top, b.top) > innerHeight) return;
      const from = `translate(${a.x-b.x}px, ${a.y-b.y}px) scale(${a.width/b.width}, ${a.height/b.height})`;
      Motion.animate(image, {transform: [from, "none"]},
        {type: Motion.spring, duration: .5, bounce: .06});
    });
  };
});

function updateScore(card, rank, value) {
  card.querySelector(".rank").textContent = "#" + String(rank).padStart(2, "0");
  card.querySelector(".value").textContent = score(value);
  card.style.setProperty("--level", Math.max(0, value) * 100 + "%");
}

// Capture the current on-screen positions, including any unfinished movement.
// Only restart motion when the order actually changes.
function animateRanking(output, order) {
  const cards = [...output.children];
  if (cards.length === order.length && cards.every((card, i) => order[i] === card)) return;
  if (reducedMotion.matches || !output.offsetWidth) {
    output.replaceChildren(...order);
    return;
  }
  const before = new Map(cards.map(card => [card, card.getBoundingClientRect()]));
  cards.forEach(card => card.getAnimations().forEach(animation => animation.cancel()));
  for (const card of cards) if (!order.includes(card)) card.remove();
  order.forEach((card, index) => {
    if (output.children[index] !== card) output.insertBefore(card, output.children[index] || null);
  });
  const after = order.map(card => card.getBoundingClientRect());
  order.forEach((card, i) => {
    if (!before.has(card)) {
      card.animate([{opacity: 0, transform: "scale(.96)"}, {opacity: 1, transform: "none"}], {duration: 240});
      return;
    }
    const dx = before.get(card).left - after[i].left;
    const dy = before.get(card).top - after[i].top;
    if (dx || dy) card.animate([
      {transform: "translate(" + dx + "px, " + dy + "px)", opacity: .82},
      {transform: "none", opacity: 1}
    ], {duration: 330, easing: "cubic-bezier(.22,.72,.18,1)"});
  });
}

function icon(name) {
  const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
  const use = document.createElementNS(svg.namespaceURI, "use");
  svg.setAttribute("class", "icon");
  svg.setAttribute("aria-hidden", "true");
  use.setAttribute("href", "#" + name);
  svg.append(use);
  return svg;
}

function action(label, onClick, className) {
  const button = node("button", label, className);
  button.type = "button";
  button.addEventListener("click", onClick);
  return button;
}

// Sort the full set before slicing. Page changes need no additional model calls.
function paginate(controls, rows, draw, size = 12) {
  const pages = Math.ceil(rows.length / size);
  function show(page) {
    const start = page * size;
    draw(rows.slice(start, start + size), start);
    controls.replaceChildren();
    if (pages <= 1) return;
    const go = next => {
      show(next);
      if (controls.closest("dialog")) drawer.scrollTop = 0;
      else controls.parentElement.querySelector(".results-bar").scrollIntoView({block: "start"});
    };
    const prev = action("上一页", () => go(page - 1));
    const next = action("下一页", () => go(page + 1));
    prev.disabled = page === 0;
    next.disabled = page === pages - 1;
    const jump = node("select");
    jump.setAttribute("aria-label", "跳转页码");
    for (let i = 0; i < pages; i++) jump.add(new Option((i + 1) + " / " + pages, i));
    jump.value = page;
    jump.onchange = () => go(Number(jump.value));
    controls.append(prev, jump, next);
  }
  show(0);
}

function storageWarning() {
  $("#notice").hidden = false;
  $("#notice").textContent = "浏览器未能保存记录，当前更改可能只在本页有效。";
}

function readList(key) {
  try {
    const value = JSON.parse(localStorage.getItem("lens." + key) || "[]");
    return Array.isArray(value) ? value : [];
  } catch {
    storageWarning();
    return [];
  }
}

function saveList(key, list) {
  try {
    localStorage.setItem("lens." + key, JSON.stringify(list));
  } catch {
    storageWarning();
  }
}

let favorites = new Set();
let searches = [];
const names = {find: "文本搜图", captions: "图片搜文", search: "综合搜索", text: "文字对照", image: "图片对照"};

function showDrawer(view, title, ...content) {
  drawer.dataset.view = view;
  $("#drawer-title").textContent = title;
  drawerBody.replaceChildren(...content);
  if (!drawer.open) drawer.showModal();
  drawer.scrollTop = 0;
  if (!reducedMotion.matches && view !== "photo") drawerBody.animate(
    [{opacity: .35, transform: "translateY(8px)"}, {opacity: 1, transform: "none"}],
    {duration: 225, easing: "ease-out"});
}

$("#dismiss").onclick = () => drawer.close();
drawer.addEventListener("click", event => {
  if (event.target === drawer) {
    const box = drawer.getBoundingClientRect();
    if (event.clientX < box.left || event.clientX > box.right ||
        event.clientY < box.top || event.clientY > box.bottom) drawer.close();
  }
});

function syncBookmarks() {
  $("#count").textContent = favorites.size;
  for (const button of document.querySelectorAll("[data-save]")) {
    const id = Number(button.dataset.save);
    const saved = favorites.has(id);
    button.setAttribute("aria-pressed", saved);
    button.title = (saved ? "取消收藏图 " : "收藏图 ") + id;
    button.setAttribute("aria-label", button.title);
  }
}

function bookmark(id) {
  const button = action("", () => {
    if (favorites.has(id)) favorites.delete(id);
    else favorites.add(id);
    saveList("favorites", [...favorites]);
    if (!reducedMotion.matches) {
      button.animate({scale: [1, .83, 1.14, 1]}, {duration: 330});
      $("#count").animate({scale: [1, 1.28, 1]}, {duration: 300});
    }
    if (button.closest(".saved-grid")) openFavorites();
    syncBookmarks();
  }, "round save");
  button.dataset.save = id;
  button.innerHTML = '<svg class="icon" aria-hidden="true"><use href="#bookmark"/></svg>';
  return button;
}

function tile(id, rank, value) {
  const record = gallery.get(id);
  const card = node("article", undefined, "tile");
  const preview = action("", () => showPhoto(id, card), "preview");
  const image = photo(record.image, record.headline);
  if (!rank) image.loading = "lazy";
  preview.append(image, icon("expand"));
  const info = node("div", undefined, "tile-info");
  const line = node("div", undefined, "line meta");
  preview.append(node("span", "图 " + String(id).padStart(2, "0"), "photo-number"));
  if (rank) {
    const meter = node("span", undefined, "meter");
    meter.setAttribute("aria-hidden", "true");
    line.append(meter, node("span", "", "value"));
    preview.append(node("span", "", "rank"));
  }
  const actions = node("div", undefined, "line tile-actions");
  const reverse = action("图片搜文", () => openCaptions(id), "link");
  const similar = action("用作参考图", () => useReference(id), "link");
  reverse.prepend(icon("words"));
  similar.prepend(icon("picture"));
  actions.append(reverse, similar);
  const headline = node("h3", record.headline);
  headline.title = record.headline;
  info.append(headline, line, actions);
  const visual = node("div", undefined, "tile-visual");
  visual.append(preview, bookmark(id));
  card.append(visual, info);
  card.dataset.id = id;
  if (rank) updateScore(card, rank, value);
  return card;
}

function showPhoto(id, card) {
  const ids = [...card.parentElement.children].map(item => Number(item.dataset.id));
  const origin = card.querySelector(".preview").getBoundingClientRect();
  let index = ids.indexOf(id);
  const frame = node("div", undefined, "photo-frame");
  const title = node("h3");
  const caption = node("p");
  const actions = node("div", undefined, "photo-actions");
  const prev = action("", () => paint(-1), "round previous");
  const next = action("", () => paint(1), "round next");
  prev.append(icon("arrow"));
  next.append(icon("arrow"));
  prev.setAttribute("aria-label", "上一张");
  next.setAttribute("aria-label", "下一张");
  prev.hidden = next.hidden = ids.length === 1;
  frame.append(prev, next);
  showDrawer("photo", "", frame, title, caption, actions);
  function paint(step) {
    index = (index + step + ids.length) % ids.length;
    const current = ids[index];
    const record = gallery.get(current);
    $("#drawer-title").textContent = "图 " + current + "　·　" + record.category;
    title.textContent = record.headline;
    caption.textContent = record.caption;
    actions.replaceChildren(bookmark(current),
      action("图片搜文", () => openCaptions(current), "link"),
      action("用作参考图", () => useReference(current), "primary"));
    const image = photo(record.image, record.headline);
    frame.querySelector("img")?.remove();
    frame.prepend(image);
    syncBookmarks();
    if (reducedMotion.matches || !window.Motion) return;
    if (!step) {
      const box = drawer.getBoundingClientRect();
      const dx = origin.x + origin.width / 2 - box.x - box.width / 2;
      const dy = origin.y + origin.height / 2 - box.y - box.height / 2;
      Motion.animate(drawer, {transform: [`translate(${dx}px,${dy}px) scale(${origin.width / box.width})`, "none"]},
        {type: Motion.spring, duration: .46, bounce: .035});
    } else {
      Motion.animate(image, {transform: [`translateX(${step * 28}px)`, "none"], opacity: [.2, 1]},
        {duration: .3, ease: [.2,.72,.18,1]});
    }
  }
  paint(0);
  drawer.onkeydown = event => {
    if (event.key === "ArrowLeft") paint(-1);
    if (event.key === "ArrowRight") paint(1);
  };
  drawer.addEventListener("close", () => { drawer.onkeydown = null; }, {once: true});
}

function openFavorites() {
  const list = node("div", undefined, "saved-grid");
  for (const id of [...favorites].reverse()) list.append(tile(id));
  showDrawer("favorites", "我的收藏", favorites.size ? list : node("p", "点击图片右上角的书签，把喜欢的照片存到这里。"));
  syncBookmarks();
}

// A second tab at this address shares the same bookmarks and query history.
function loadLibrary() {
  favorites = new Set(readList("favorites").filter(id => gallery.has(id)));
  searches = readList("history").filter(validEntry).slice(0, 30);
  syncBookmarks();
}

window.addEventListener("storage", event => {
  if (event.key !== null && !["lens.favorites", "lens.history"].includes(event.key)) return;
  loadLibrary();
  if (drawer.open && drawer.dataset.view === "favorites") openFavorites();
  if (drawer.open && drawer.dataset.view === "history") openHistory();
});

function validEntry(entry) {
  if (!entry || !entry.input || !Number.isFinite(entry.time)) return false;
  const p = entry.input;
  const validText = s => typeof s === "string" && s.length <= 300;
  if (entry.mode === "find") return validText(p.query) && Boolean(p.query.trim());
  if (entry.mode === "captions") return gallery.has(p.id);
  if (entry.mode === "search") {
    return validText(p.query) && (gallery.has(p.reference) || (p.reference === null && p.query.trim())) &&
           Number.isInteger(p.weight) && p.weight >= 0 && p.weight <= 100;
  }
  if (![3, 5, 10].includes(p.top_k)) return false;
  if (entry.mode === "image") return gallery.has(p.id);
  return entry.mode === "text" && validText(p.a) && validText(p.b);
}

function remember(mode, input) {
  // A slider adjustment updates the most recent weight for the same search.
  const key = ({weight, ...conditions}) => JSON.stringify(conditions);
  searches = searches.filter(item => item.mode !== mode || key(item.input) !== key(input));
  searches.unshift({mode, input, time: Date.now()});
  searches.length = Math.min(30, searches.length);
  saveList("history", searches);
}

function describe({mode, input: p}) {
  if (mode === "find") return p.query;
  if (mode === "captions") return "图 " + p.id + "　" + gallery.get(p.id).headline;
  if (mode === "text") return p.a + " / " + p.b + "　Top-" + p.top_k;
  if (mode === "image") return "图 " + p.id + "　Top-" + p.top_k;
  return [p.query, p.reference && "图 " + p.reference,
          p.query && p.reference && "图片权重 " + p.weight + "%"].filter(Boolean).join("　");
}

function replay({mode, input: p}) {
  const form = $("#" + mode + "-form");
  if (form.querySelector("fieldset:disabled, button[type=submit]:disabled")) return;
  drawer.close();
  switchMode(mode, false);
  if (mode === "find") {
    $("#description").value = p.query;
    findPictures();
  } else if (mode === "captions") {
    findCaptions(p.id);
  } else if (mode === "search") {
    query.value = p.query;
    mixedWeight = p.weight;
    useReference(p.reference);
  } else {
    for (const key of mode === "text" ? ["a", "b", "top_k"] : ["id", "top_k"]) {
      form.elements.namedItem(key).value = p[key];
    }
    run(form, mode);
  }
  window.scrollTo(0, 0);
}

function openHistory() {
  const list = node("div");
  for (const entry of searches) {
    const row = node("div", undefined, "history-row");
    const item = action("", () => replay(entry), "history-item");
    item.append(node("small", names[entry.mode] + "　" + new Date(entry.time).toLocaleString("zh-CN")),
                node("span", describe(entry)));
    const remove = action("删除", () => {
      searches = searches.filter(record => record !== entry);
      saveList("history", searches);
      openHistory();
    }, "link");
    row.append(item, remove);
    list.append(row);
  }
  if (!searches.length) list.append(node("p", "还没有搜索记录。主动搜索后，可在这里恢复最近的 30 条记录。"));
  else list.append(action("清空历史", () => {
    if (!confirm("确定清空本浏览器中的全部搜索历史？")) return;
    searches = [];
    saveList("history", searches);
    openHistory();
  }, "link clear"));
  showDrawer("history", "搜索历史", list);
}

function pickPhoto(title, selected, choose) {
  const filters = node("div", undefined, "filters");
  const category = node("select");
  category.setAttribute("aria-label", "图片分类");
  category.add(new Option("全部分类 · " + gallery.size, ""));
  const records = [...gallery.values()];
  const counts = new Map();
  for (const {category: key} of records) counts.set(key, (counts.get(key) || 0) + 1);
  for (const [key, count] of [...counts].sort((a, b) => b[1] - a[1])) {
    category.add(new Option(key + " · " + count, key));
  }
  const filter = node("input");
  filter.type = "search";
  filter.placeholder = "图片编号或英文关键词";
  filter.setAttribute("aria-label", filter.placeholder);
  filters.append(category, filter);
  const grid = node("div", undefined, "picker");
  const pages = node("div", undefined, "pager");
  function refresh() {
    const term = filter.value.trim().toLowerCase();
    const matches = records.filter(row => (!category.value || row.category === category.value) &&
      (/^\d+$/.test(term) ? row.id === Number(term) :
        (row.headline + " " + row.caption).toLowerCase().includes(term)));
    paginate(pages, matches, items => {
      grid.replaceChildren();
      if (!items.length) grid.append(node("p", "没有找到图片，请更换分类或关键词。"));
      for (const {id, image, headline, category} of items) {
        const button = action("", () => choose(id));
        button.dataset.id = id;
        button.setAttribute("aria-pressed", selected === id);
        button.append(photo(image, headline), node("span", "图 " + id + " · " + category));
        grid.append(button);
      }
    });
  }
  category.onchange = filter.oninput = refresh;
  refresh();
  showDrawer("picker", title, filters, grid, pages);
}

function displayReference() {
  const button = $("#choose");
  $("#remove").hidden = !reference;
  button.replaceChildren();
  if (reference) {
    const record = gallery.get(reference);
    button.append(photo(record.image, record.headline), node("span", "参考图 " + reference + "　更换"));
  } else {
    button.innerHTML = '<svg class="icon"><use href="#picture"/></svg><span>添加参考图</span>';
  }
}

function useReference(id) {
  if (searchForm.querySelector("fieldset").disabled) return;
  drawer.close();
  switchMode("search", false);
  reference = id;
  displayReference();
  window.scrollTo(0, 0);
  search();
}

function effectiveWeight() {
  if (!reference) return 0;
  if (!query.value.trim()) return 100;
  return mixedWeight;
}

function updateWeights() {
  const hasText = Boolean(query.value.trim());
  const both = hasText && Boolean(reference);
  $("#mix-controls").hidden = !both;
  weight.disabled = !both;
  $("#balance").disabled = !both;
  const percent = effectiveWeight();
  weight.value = percent;
  $("#image-weight").textContent = percent + "%";
  $("#text-weight").textContent = (hasText ? 100 - percent : 0) + "%";
  weight.setAttribute("aria-valuetext", "图片 " + percent + "%");
  $("#weight-help").textContent = both ? "拖动滑块即时调整排名，结果不含参考图。" :
    reference ? "仅按图片相似度排序，输入英文描述即可综合搜索。" :
    "选择一张参考图，即可调整文字和图片的权重。";
}

function renderRanking() {
  // 滑块给出图片权重的百分数。两种相似度已由 Python 算好，拖动时只需重排。
  const imageWeight = effectiveWeight() / 100;
  const textWeight = 1 - imageWeight;
  const ranking = [];
  for (const candidate of lastSearch.candidates) {
    // 单独使用文字或图片时，另一项没有分数，在加权和中按 0 处理。
    const textScore = candidate.text ?? 0;
    const imageScore = candidate.image ?? 0;
    const score = textWeight * textScore + imageWeight * imageScore;
    ranking.push({id: candidate.id, value: score});
  }
  ranking.sort((first, second) => second.value - first.value);
  const output = $("#search-output");
  paginate($("#search-pages"), ranking, (rows, start) => {
    const order = rows.map(({id, value}, i) => {
      const card = output.querySelector('[data-id="' + id + '"]');
      if (!card) return tile(id, start + i + 1, value);
      updateScore(card, start + i + 1, value);
      return card;
    });
    animateRanking(output, order);
    syncBookmarks();
  });
  $("#total").textContent = ranking.length + " 张";
  const status = $("#search-status");
  if (imageWeight === 0) {
    status.textContent = "按文字相似度排序";
  } else if (imageWeight === 1) {
    status.textContent = "按图片相似度排序";
  } else {
    status.textContent = "按图文加权分数排序";
  }
}

function currentSearch() {
  return lastSearch && query.value.trim() === lastSearch.query && reference === lastSearch.reference;
}

function saveSearch() {
  if (currentSearch()) remember("search", {query: lastSearch.query, reference, weight: mixedWeight});
}

async function search(record = true) {
  const fieldset = searchForm.querySelector("fieldset");
  if (fieldset.disabled) return;
  const input = {query: query.value.trim(), reference};
  lastSearch = null;
  updateWeights();
  $("#total").textContent = "";
  $("#search-output").replaceChildren();
  $("#search-pages").replaceChildren();
  if (!input.query && !reference) {
    $("#search-status").textContent = "请输入描述或选择一张参考图。";
    query.focus();
    return;
  }
  fieldset.disabled = true;
  $("#search-output").setAttribute("aria-busy", "true");
  $("#search-status").textContent = "正在搜索…";
  try {
    const data = await post("/api/search", input);
    lastSearch = {...input, candidates: data.candidates};
    renderRanking();
    if (record) saveSearch();
  } catch (error) {
    $("#search-status").textContent = "搜索失败，请重试。" + error.message;
  } finally {
    fieldset.disabled = false;
    $("#search-output").removeAttribute("aria-busy");
  }
}

async function post(path, values) {
  const response = await fetch(path, {
    method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify(values)
  });
  const result = await response.json();
  if (!response.ok) throw new Error(result.error || "查询失败。");
  return result;
}

async function findPictures(record = true) {
  const query = $("#description").value.trim();
  const status = $("#find-status");
  const output = $("#find-output");
  const form = $("#find-form");
  $("#find-pages").replaceChildren();
  if (!query) {
    output.replaceChildren();
    status.textContent = "请输入英文描述。";
    return;
  }
  output.setAttribute("aria-busy", "true");
  for (const control of form.elements) control.disabled = true;
  status.textContent = "正在搜索…";
  try {
    const {candidates} = await post("/api/search", {query});
    candidates.sort((a, b) => b.text - a.text);
    paginate($("#find-pages"), candidates, (rows, start) => {
      output.replaceChildren(...rows.map(({id, text}, i) => tile(id, start + i + 1, text)));
      enterResults(output);
      syncBookmarks();
    });
    status.textContent = "按相似度排序";
    for (const example of form.querySelectorAll(".examples button")) {
      example.setAttribute("aria-pressed", example.textContent === query);
    }
    if (record) remember("find", {query});
  } catch (error) {
    output.replaceChildren();
    status.textContent = error.message;
  } finally {
    output.removeAttribute("aria-busy");
    for (const control of form.elements) control.disabled = false;
  }
}

$("#find-form").onsubmit = event => {
  event.preventDefault();
  findPictures();
};
$("#description").oninput = () => {
  $("#find-status").textContent = "按回车或点击搜图更新结果。";
};
$(".examples").onclick = event => {
  if (!event.target.matches("button:enabled")) return;
  $("#description").value = event.target.textContent;
  $("#find-form").requestSubmit();
};

function openCaptions(id) {
  drawer.close();
  switchMode("captions", false);
  window.scrollTo(0, 0);
  findCaptions(id);
}

function quickPhotos(selected) {
  const ids = [...gallery.keys()].slice(0, 10);
  if (!ids.includes(selected)) ids[ids.length - 1] = selected;
  $("#photos").replaceChildren(...ids.map(id => {
    const button = action("", () => findCaptions(id));
    button.dataset.id = id;
    button.setAttribute("aria-pressed", id === selected);
    button.append(photo(gallery.get(id).image, "图 " + id));
    return button;
  }));
  $("#browse").onclick = () => pickPhoto("选择图片搜文", selected, openCaptions);
}

let captionRequest = 0;
async function findCaptions(id, record = true) {
  const request = ++captionRequest;
  const status = $("#captions-status");
  const output = $("#captions-output");
  quickPhotos(id);
  $("#captions-pages").replaceChildren();
  output.replaceChildren();
  status.textContent = "正在匹配…";
  try {
    const {matches} = await post("/api/captions", {id});
    if (request !== captionRequest) return;
    const source = gallery.get(id);
    const preview = node("div", undefined, "source-photo");
    preview.append(photo(source.image, "图 " + id), bookmark(id));
    const list = node("div", undefined, "matches");
    output.append(preview, list);
    paginate($("#captions-pages"), matches, rows => {
      list.replaceChildren(...rows.map(match => {
        const text = gallery.get(match.id);
        const row = node("article");
        row.dataset.id = match.id;
        row.append(node("span", "#" + match.rank + "　相似度 " + score(match.score), "score"),
                   node("h3", text.headline), node("p", text.caption));
        return row;
      }));
      enterResults(list);
    }, 10);
    syncBookmarks();
    status.textContent = "图 " + id + "　共 " + matches.length + " 条候选文本";
    if (record) remember("captions", {id});
  } catch (error) {
    if (request === captionRequest) status.textContent = error.message;
  }
}

searchForm.onsubmit = event => {
  event.preventDefault();
  search();
};
$("#choose").onclick = () => pickPhoto("选择参考图", reference, useReference);
$("#remove").onclick = () => useReference(null);
$("#favorites").onclick = openFavorites;
$("#recent").onclick = openHistory;
query.oninput = () => {
  updateWeights();
  if (currentSearch()) renderRanking();
  else {
    $("#search-status").textContent = "条件已修改，按回车或点击搜索更新结果。";
    $("#search-output").replaceChildren();
    $("#search-pages").replaceChildren();
    $("#total").textContent = "";
  }
};
weight.oninput = () => {
  mixedWeight = Number(weight.value);
  updateWeights();
  if (currentSearch()) renderRanking();
};
weight.onchange = saveSearch;
$("#balance").onclick = () => {
  weight.value = 50;
  weight.oninput();
  saveSearch();
};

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
    card.append(photo(record.image, record.headline), title, bookmark(item.id));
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
  enterResults(comparison);
}

function renderImage(output, result) {
  const columns = node("div", undefined, "image-comparison");
  const source = node("div", "收藏原图", "original-save");
  source.append(bookmark(result.variants[0].original_pair.id));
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
  output.replaceChildren(source, columns);
  enterResults(columns);
}

async function run(form, mode, record = true) {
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
    const result = await post("/api/compare-" + mode, values);
    if (mode === "text") {
      renderText(output, result, values);
      status.textContent = `Top-${values.top_k} 重合 ${result.overlap} 张 · 第一、二名分差 A ${score(result.margins[0])} / B ${score(result.margins[1])} · ${result.elapsed_ms} ms`;
    } else {
      renderImage(output, result);
      status.textContent = `图库第 ${values.id} 张 · 三种输入各比较 ${gallery.size} 条文本 · ${result.elapsed_ms} ms`;
    }
    syncBookmarks();
    if (record) remember(mode, values);
  } catch (error) {
    status.textContent = `查询失败：${error.message}`;
  } finally {
    button.disabled = false;
  }
}

function switchMode(mode, preview = true) {
  $("#more").open = false;
  for (const tab of document.querySelectorAll("[data-mode]")) {
    const active = tab.dataset.mode === mode;
    tab.setAttribute("aria-pressed", active);
    $("#" + tab.dataset.mode + "-panel").hidden = !active;
  }
  moveIndicator();
  if (!preview || !gallery.size) return;
  if (mode === "captions" && !$("#captions-status").textContent) findCaptions(7, false);
  if (mode === "search" && !$("#search-status").textContent) search(false);
  if (mode === "text" && !$("#text-status").textContent &&
      !textForm.querySelector("[type=submit]").disabled) run(textForm, "text", false);
}

document.addEventListener("click", event => {
  if (!event.target.closest("#more")) $("#more").open = false;
});
document.addEventListener("keydown", event => {
  if (event.key === "Escape") $("#more").open = false;
});

for (const tab of document.querySelectorAll("[data-mode]")) {
  tab.onclick = () => switchMode(tab.dataset.mode);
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
    $("#gallery-size").textContent = gallery.size;
    if (gallery.size > 10) {
      $("#browse").hidden = false;
      $("#browse").textContent = "浏览全部 " + gallery.size + " 张 ↗";
      $("#description").value = "a car";
      $(".examples").replaceChildren(node("span", "试试这些"),
        ...["a car", "a red sports car", "a blue car", "a pizza", "a beach"].map(label => {
          const button = node("button", label);
          button.type = "button";
          return button;
        }));
      reference = 72;
      query.value = "a red vintage car";
    }
    for (const [form, mode] of forms) {
      form.querySelector("button[type=submit]").disabled = false;
      form.addEventListener("submit", event => {
        event.preventDefault();
        run(form, mode);
      });
    }
    loadLibrary();
    displayReference();
    searchForm.querySelector("fieldset").disabled = false;
    $("#find-form [type=submit]").disabled = false;
    switchMode($('[data-mode][aria-pressed=true]').dataset.mode);
    await findPictures(false);
  } catch (error) {
    $("#notice").hidden = false;
    $("#notice").textContent = "图库加载失败，请刷新页面。";
  }
}

new ResizeObserver(moveIndicator).observe($("nav"));
loadGallery();
