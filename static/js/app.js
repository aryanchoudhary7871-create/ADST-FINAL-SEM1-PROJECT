(() => {
  const byId = id => document.getElementById(id);
  const safeText = value => value === null || value === undefined || value === "" ? "N/A" : String(value);
  const themeButtons = [...document.querySelectorAll("[data-theme-choice]")];
  function setTheme(theme, persist=true) {
    if (!new Set(["bgmi", "gunmetal"]).has(theme)) return;
    document.body.dataset.theme = theme;
    themeButtons.forEach(button => button.setAttribute("aria-pressed", String(button.dataset.themeChoice === theme)));
    if (persist) {
      try { localStorage.setItem("esports-theme", theme); } catch {}
    }
  }
  let savedTheme = "bgmi";
  try { savedTheme = localStorage.getItem("esports-theme") || savedTheme; } catch {}
  setTheme(savedTheme, false);
  themeButtons.forEach(button => button.addEventListener("click", () => setTheme(button.dataset.themeChoice)));

  function setOptions(select, items, label, selected="") {
    if (!select) return;
    select.replaceChildren(new Option(label, ""));
    items.forEach(item => {
      const option = new Option(item.label, item.value);
      if (String(item.value) === String(selected)) option.selected = true;
      select.add(option);
    });
  }
  async function getJson(url) {
    const response = await fetch(url, {headers:{"Accept":"application/json"}});
    if (!response.ok) throw new Error(`Request failed (${response.status})`);
    return response.json();
  }
  const game=byId("game-select"), tournament=byId("tournament-select"), team=byId("team-select");
  const map=byId("map-select"), stage=byId("stage-select"), beforeMatch=byId("before-match-select");
  async function updateTournaments(keep="") {
    if (!game || !tournament) return;
    const rows=await getJson(`/api/tournaments?game=${encodeURIComponent(game.value)}`);
    setOptions(tournament, rows.map(x=>({label:`${x.tournament_name||x.tournament_id}${x.year?` · ${x.year}`:""}`,value:x.tournament_id})), "Select a loaded tournament", keep);
    await updateTeamsAndContexts();
  }
  async function updateTeamsAndContexts(keep="") {
    if (!game) return;
    const query=new URLSearchParams({game:game.value,tournament_id:tournament?.value||""});
    const teams=await getJson(`/api/teams?${query}`);
    setOptions(team, teams.map(x=>({label:x.team_name||x.team_id,value:x.team_id})), "Select a team", keep);
    const contexts=await getJson(`/api/contexts?${query}`);
    setOptions(map,(contexts.maps||[]).map(x=>({label:x,value:x})),"Optional: observed map");
    setOptions(stage,(contexts.stages||[]).map(x=>({label:x,value:x})),"Optional: observed stage");
    if(beforeMatch){const numbers=contexts.match_numbers||[];const next=contexts.next_match_number||1;setOptions(beforeMatch,[...numbers.map(n=>({label:`Before Match ${n}`,value:n})),{label:`Next match (after Match ${next-1})`,value:next}],"Choose prediction cutoff",next);}
  }
  game?.addEventListener("change",async()=>{
    try {
      const configured=await getJson("/api/games");
      const selected=configured.find(item=>item.id===game.value);
      if(form) form.dataset.dropEnabled=selected?.drop_prediction?"true":"false";
      await updateTournaments();
    } catch(error) { showError(error); }
  });
  tournament?.addEventListener("change",()=>updateTeamsAndContexts().catch(showError));

  function element(tag, className, text) {
    const node=document.createElement(tag);
    if (className) node.className=className;
    if (text !== undefined) node.textContent=safeText(text);
    return node;
  }
  function showError(error) {
    const target=byId("prediction-results");
    if (!target) return;
    target.replaceChildren(element("div","flash warning",error.message||error));
  }
  function renderResult(target, result) {
    target.replaceChildren();
    const title=element("div","section-head");
    const titleBox=element("div"); titleBox.append(element("p","eyebrow","MODEL OUTPUT"),element("h2","","Forecast & context"));
    title.append(titleBox,element("span","tag",`${result.historical_matches} historical matches`)); target.append(title);
    const grid=element("div","result-grid");
    const outputs=result.predictions||{};
    const labels={strategy:"Likely strategy",drop:"Likely drop location",win:"Win probability",placement:"Expected placement"};
    Object.entries(labels).forEach(([key,label])=>{
      if(key==="drop" && form.dataset.dropEnabled!=="true") return;
      const value=outputs[key]; if (!value) return;
      const card=element("article","result-card"); card.append(element("small","",label));
      if(key==="win") { card.append(element("strong","",`${(value.probability*100).toFixed(1)}%`),element("span","","Model-estimated probability")); }
      else if(key==="placement") { card.append(element("strong","",`#${Number(value.estimate).toFixed(1)}`),element("span","",`Estimated range #${Math.round(value.range[0])}–#${Math.round(value.range[1])}`)); }
      else { card.append(element("strong","",value.label),element("span","",value.confidence==null?"Model output":`${(value.confidence*100).toFixed(0)}% model confidence`)); }
      grid.append(card);
    });
    target.append(grid);
    const stats=result.historical_stats||{}; const panel=element("section","panel"); panel.append(element("h3","","Recent form"));
    const statGrid=element("div","stats-grid compact");
    [["Average placement",stats.avg_placement],["Average kills",stats.avg_kills],["Average points",stats.avg_points],["Wins",stats.wins]].forEach(([label,value])=>{
      const card=element("div","stat-card");card.append(element("span","",label),element("strong","",value==null?"N/A":Number(value).toFixed(label==="Wins"?0:1)));statGrid.append(card);
    });
    panel.append(statGrid);
    panel.append(element("p","subtle",`Last five placement values: ${(stats.recent_placements||[]).map(safeText).join(" · ")||"N/A"} · trend: ${safeText(stats.placement_trend)}`));
    if(result.recommendations?.length){panel.append(element("h3","","Why this prediction?"));const list=element("ul","recommendations");result.recommendations.forEach(note=>{
      const item = typeof note === "string" ? note : (note?.text ?? note?.label ?? "Recommendation");
      const label = note && typeof note === "object" && note.label ? `${note.label}: ` : "";
      list.append(element("li","",`${label}${item}`));
    });panel.append(list);}
    if(result.feature_importance?.length){panel.append(element("h3","","Key model factors"));const list=element("ul","recommendations");result.feature_importance.slice(0,5).forEach(item=>list.append(element("li","",`${item.feature}: ${(item.importance*100).toFixed(1)}% normalized holdout importance`)));panel.append(list);}
    target.append(panel);
  }
  const form=byId("prediction-form");
  form?.addEventListener("submit",async event=>{
    event.preventDefault();
    const target=byId("prediction-results"), button=form.querySelector("button[type=submit]");
    const original=button.textContent; button.disabled=true; button.textContent="Analyzing historical data…";
    target.replaceChildren(element("div","notice","Analyzing historical data…"));
    try {
      const payload=Object.fromEntries(new FormData(form).entries());
      const response=await fetch(form.dataset.predictUrl,{method:"POST",headers:{"Content-Type":"application/json","Accept":"application/json"},body:JSON.stringify(payload)});
      const result=await response.json(); if(!response.ok) throw new Error(result.error||`Prediction failed (${response.status})`);
      renderResult(target,result);
    } catch(error) { showError(error); }
    finally {button.disabled=false;button.textContent=original;}
  });
})();
