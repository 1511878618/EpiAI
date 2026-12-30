"use strict";
const $ = q => document.querySelector(q);
const $$ = q => Array.from(document.querySelectorAll(q));
const groups = $$("#filters button");
const topics = $$("#lessons .topic").map(section => ({
  section,
  entries: Array.from(section.querySelectorAll("a"), link => ({
    link,
    keywords: [link.textContent, link.dataset.tags].join(" ").toLowerCase()
  }))
}));
const query = $("#query");

function showGroup(active) {
  const terms = query.value.trim().toLowerCase().split(/\s+/);
  const search = !!terms[0];
  groups.forEach(b => b.setAttribute("aria-pressed", String(!search && active === b.dataset.group)));
  let count = 0;
  for (const {section, entries} of topics) {
    let matches = 0;
    const inGroup = active === "all" || section.dataset.group === active;
    for (const {link, keywords} of entries) {
      const show = search ? terms.every(term => /^[dp]?[0-9]{2}$/.test(term)
        ? link.dataset.number.toLowerCase() === term
        : ["ml", "dl", "ts", "rf"].includes(term) ? keywords.split(/[^a-z0-9]+/).includes(term)
        : keywords.includes(term)) : inGroup;
      link.hidden = !show;
      if (show) matches++;
    }
    section.hidden = matches === 0;
    count += matches;
  }
  $("#empty").hidden = count > 0;
  $("#summary").textContent = search ? "共找到 " + count + " 课" : "";
  history.replaceState({group: active, query: query.value}, "");
}
let active = groups.some(b => b.dataset.group === history.state?.group) ? history.state.group : "all";
query.value = history.state?.query || "";
groups.forEach(button => button.addEventListener("click", () => {
  active = button.dataset.group;
  query.value = "";
  showGroup(active);
  $("#courses").scrollIntoView({block:"start"});
}));
query.addEventListener("input", () => showGroup(active));
document.addEventListener("keydown", event => {
  if(event.key === "/" && event.target !== query && !event.ctrlKey && !event.altKey && !event.metaKey){
    event.preventDefault();
    query.focus();
    query.select();
  }
});
showGroup(active);

const chart = $("#chart");
const tip = $("#tip");
const plots = $$("#chart .plot");
const buttons = $$("#lead button");
let index = 0;
function hideTip() {
  tip.hidden = true;
  plots.forEach(svg => svg.querySelector(".pointer").setAttribute("visibility","hidden"));
}
buttons.forEach((button,i) => button.addEventListener("click", () => {
  hideTip();
  plots.forEach((s,n) => s.toggleAttribute("hidden",i !== n));
  buttons.forEach((b,n) => b.setAttribute("aria-pressed", String(i === n)));
}));
plots.forEach(svg => {
  const data = JSON.parse(svg.dataset.values);
  const cursor = svg.querySelector(".pointer");
  function inspect(i) {
    index = Math.min(data.length - 1, Math.max(0, i));
    const [x,date,actual,prediction] = data[index];
    cursor.setAttribute("transform", "translate(" + x + " 0)");
    cursor.setAttribute("visibility", "visible");
    tip.textContent = date + "\n实测 " + actual + " 例\n预测 " + prediction.toFixed(2) + " 例";
    tip.hidden = false;
    const px = x / svg.viewBox.baseVal.width * svg.getBoundingClientRect().width;
    tip.style.left = (px > chart.clientWidth * .57 ? px - tip.offsetWidth - 9 : px + 9) + "px";
  }
  svg.addEventListener("pointermove", event => {
    const box = svg.getBoundingClientRect();
    const x = (event.clientX - box.left) / box.width * svg.viewBox.baseVal.width;
    inspect(Math.round((x - data[0][0]) / (data[data.length-1][0]-data[0][0]) * (data.length-1)));
  });
  svg.addEventListener("pointerleave", hideTip);
  svg.addEventListener("blur", hideTip);
  svg.addEventListener("keydown", event => {
    if (event.key === "Escape") return hideTip();
    if (["ArrowLeft","ArrowRight"].includes(event.key)) {
      event.preventDefault();
      inspect(index + (event.key === "ArrowLeft" ? -1 : 1));
    }
  });
});
