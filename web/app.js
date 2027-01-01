const $=s=>document.querySelector(s);
const esc=v=>String(v??'').replace(/[&<>"']/g,c=>'&#'+c.charCodeAt(0)+';');
const num=v=>Math.round(v||0).toLocaleString('en-IN'), rs=v=>'₹'+num(v);
const nice=k=>esc(String(k).replace(/_/g,' '));
async function api(path,body){
  const r=await fetch(path,body&&{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(body)});
  const d=await r.json(); if(!r.ok) throw new Error(d.error||r.statusText); return d;
}
const tree=o=>o===null||typeof o!=='object'?esc(typeof o==='number'?+o.toFixed(4):o)
  :'<div class="tbl-wrap"><table>'+Object.entries(o).map(([k,v])=>`<tr><th align="left">${nice(k)}</th><td>${tree(v)}</td></tr>`).join('')+'</table></div>';
const fold=o=>Object.entries(o||{}).map(([k,v])=>`<details class="card"><summary>${nice(k)}</summary>${tree(v)}</details>`).join('');
const card=(title,html)=>`<section class="card"><div class="card-head"><h2>${title}</h2></div>${html}</section>`;
const stat=(k,v,s,c='')=>`<div class="stat ${c}"><div class="kv">${k}</div><div class="big-num">${v}</div><div class="sub-line">${s}</div></div>`;
const resultCard=(title,value,note,kind='')=>`<section class="result-card ${kind}"><h4>${esc(title)}</h4><div class="big-num">${esc(value)}</div><p class="sub-line">${esc(note)}</p></section>`;
const fixed=(v,n=4)=>Number(v).toFixed(n);
const percent=v=>(Number(v)*100).toFixed(1)+'%';

function applyTheme(theme){
  const dark=theme==='dark';
  document.documentElement.dataset.theme=dark?'dark':'light';
  $('#themeIcon').textContent=dark?'☀':'☾';
  $('#themeLabel').textContent=dark?'Light theme':'Dark theme';
  $('#themeToggle').setAttribute('aria-label',`Switch to ${dark?'light':'dark'} theme`);
  $('#themeToggle').setAttribute('aria-pressed',String(dark));
}
let savedTheme;
try{
  savedTheme=window.localStorage.getItem('spendItRightTheme');
}catch(error){
  console.warn('Theme preference could not be read from local storage.',error);
}
applyTheme(savedTheme==='dark'||savedTheme==='light'
  ?savedTheme
  :(window.matchMedia('(prefers-color-scheme: dark)').matches?'dark':'light'));
$('#themeToggle').addEventListener('click',()=>{
  const theme=document.documentElement.dataset.theme==='dark'?'light':'dark';
  applyTheme(theme);
  try{
    window.localStorage.setItem('spendItRightTheme',theme);
  }catch(error){
    console.warn('Theme preference could not be saved to local storage.',error);
  }
});

function renderResults(r){
  const intel=r?.intel||{}, seen=intel.trained_creators, unseen=intel.unseen_creators;
  if(!seen||!unseen)return fold(r);
  const seenGain=seen.bootstrap||{}, unseenGain=unseen.bootstrap||{};
  const tiers=intel.trained_creator_follower_band_slices||[];
  const weakTier=tiers.find(x=>x.follower_band==='50000-249999');
  const limited=intel.unseen_three_posts_only||{};
  const trend=r.trend||{}, spending=r.spending||{}, totals=spending.totals||{};
  const changes=spending.selection_changes||{}, auditor=r.auditor||{};
  const altered=spending.altered_test||{}, alteredTotals=altered.totals||{};
  const alteredDates=altered.per_date||[];
  const alteredSpendWith=alteredDates.reduce((sum,row)=>sum+(row.with_auditor_altered_spend_inr||0),0);
  const alteredSpendWithout=alteredDates.reduce((sum,row)=>sum+(row.without_auditor_altered_spend_inr||0),0);
  const llm=intel.llm_baseline||{};
  const sourceDate=r.data?.collection_date||'unavailable';
  const endDate=r.data?.data_end||'unavailable';
  const cards=[
    resultCard('Seen-creator log-ratio MAE: model vs baseline',
      `${fixed(seen.model_mae)} vs ${fixed(seen.baseline_mae)}`,
      `${num(seen.n_posts)} posts / ${num(seen.n_creators)} creators · gain ${fixed(seenGain.mean)}; 95% creator-bootstrap CI ${fixed(seenGain.ci_low)} to ${fixed(seenGain.ci_high)}.`),
    resultCard('Held-out log-ratio MAE: model vs baseline',
      `${fixed(unseen.model_mae)} vs ${fixed(unseen.baseline_mae)}`,
      `${num(unseen.n_posts)} posts / ${num(unseen.n_creators)} creators · gain CI ${fixed(unseenGain.ci_low)} to ${fixed(unseenGain.ci_high)}; includes zero.`),
    resultCard('Held-out: latest three posts only',
      `${fixed(limited.model_mae)} vs ${fixed(limited.baseline_mae)}`,
      `${num(limited.n_posts)} posts · ${percent(limited.range_coverage)} range coverage. Report-only; no observed improvement.`),
    resultCard('Seen-creator interval coverage',
      percent(seen.range_coverage),
      `Nominal 80% interval · mean width ${fixed(seen.range_width)} vs ${fixed(seen.baseline_range_width)} baseline.`),
    weakTier&&resultCard('Calibration warning: 50k–249,999 tier',
      percent(weakTier.range_coverage),
      `${num(weakTier.n_posts)} posts / ${num(weakTier.n_creators)} creators; below the nominal 80% interval target.`,'warning'),
    resultCard('Trend Scout top-10 hits',
      `${fixed(trend.avg_hits,2)} vs ${fixed(trend.momentum_avg_hits,2)} momentum`,
      `${num(trend.n_fixed_topics||0)} fixed topics · random expectation ${fixed(trend.random_avg,2)} · ${num((trend.dates||[]).length)} final dates; Scout underperformed both.`),
    resultCard('Observed next-28-day views across five dates',
      `${num(totals.full)} vs ${num(totals.planner_baseline)}`,
      'Full plan vs planner baseline; the full plan also trailed the most-followed baseline. Not evidence of causal lift.'),
    resultCard('Agent-removal sensitivity',
      `${num(changes.no_trend?.n_changed_dates||0)} / 5; ${num(changes.no_intel?.n_changed_dates||0)} / 5`,
      `Dates changed after removing Trend Scout / Influencer Intel. Removing Auditor changed ${num(changes.no_auditor?.n_changed_dates||0)} / 5. Trend scores shifted, but not the selected set.`),
    resultCard('Auditor injected-history test',
      `${fixed(auditor.ours?.avg_caught_out_of_10,2)} / 10 vs ${fixed(auditor.baseline?.avg_caught_out_of_10,2)} / 10`,
      `${num(auditor.ours?.draws?.length||0)} stress draws; ${num(auditor.ours?.draws_with_6_or_more||0)} reached 6+ caught. Not labeled real-world audit accuracy.`),
    alteredDates.length&&resultCard('Auditor plan test with altered creators',
      `${num(alteredTotals.with_auditor)} vs ${num(alteredTotals.without_auditor)} views`,
      `Altered creators earn zero; selected altered posts still cost ₹${num(alteredSpendWith)} with Auditor / ₹${num(alteredSpendWithout)} without. ${num(alteredDates.length)} plan dates; injected-history test only.`),
    resultCard('Prompted LLM baseline',
      `${num(llm.n_posts||0)} / ${num(llm.n_requested||200)} posts`,
      llm.status==='missing'?'Not run: no LLM API key was configured; cost and latency are unknown.':'Status: '+(llm.status||'unknown')),
  ].filter(Boolean).join('');
  return `<h2 class="results-title">Measured results</h2>
    <p class="results-caveat" role="note">Historical YouNiverse snapshot: crawl ${esc(sourceDate)}, observations through ${esc(endDate)}. Model MAE is on log((views + 1) / (usual + 1)); positive bootstrap gain means lower error than the usual-result baseline. These are sample backtests, not current creator forecasts or causal campaign evidence.</p>
    <div class="result-grid" role="region" aria-label="Benchmark summary">${cards}</div>
    <details class="card"><summary>Full metrics and evaluation details</summary>${fold(r)}</details>`;
}

function renderChips(b){
  if(!b)return;
  $('#briefChips').innerHTML=[b.goal,b.audience,...(b.target_categories||b.categories||b.topics||[]),...(b.avoid_risks||[]).map(a=>'Avoid: '+a.replace(/_/g,' '))]
    .filter(Boolean).map(x=>`<span class="chip">${esc(x)}</span>`).join('');
}
function renderPlan(p,approved,meta){
  const el=$('#tab-plan');
  if(p.error){el.innerHTML=`<div class="error-box" role="alert">${esc(p.error)}</div>`;return;}
  const e=p.expected;
  el.innerHTML=`<div class="hero">
    ${stat('Budget',rs(p.budget),'for this plan')}
    ${stat('Planned spend',rs(p.spent),rs(p.left)+' unspent')}
    ${stat('Historical expected views',num(e.base),`Historical 80% range ${num(e.low)}–${num(e.high)}`)}
    ${stat('Creators',p.n_creators,p.n_mega+' with 10 lakh+ followers')}</div>
  ${meta?.llm?`<p class="plan-meta">Plan built in ${esc(meta.elapsed_ms)} ms · language layer: ${esc(meta.llm.mode)}, ${esc(meta.llm.model)} · cost ${rs(meta.llm.cost_inr)}</p>`:''}
  <div class="card approve-row" id="approval"></div>
  ${card('What would change this plan',`<ul class="reasons">${p.what_would_change.map(x=>`<li>${esc(x)}</li>`).join('')}</ul>`)}
  <h2>Creators to back</h2>
  ${p.creators.map((c,i)=>card(`${i+1}. ${esc(c.name)} <span class="creator-handle">${esc(c.handle)} · ${esc(c.creator_id)}</span>`,
    `<p><b>${rs(c.cost)}</b> for ${c.posts} post(s), ${num(c.followers)} followers</p>
     <p>Historical estimate per post: <b>${num(c.expected.base)}</b> (80% range ${num(c.expected.low)} to ${num(c.expected.high)})</p>
     <p class="risk-line"><b>Content risk:</b> ${esc(c.evidence?.avoided_content||'Not scored: no labeled content-risk data is available.')} Review source posts before approval.</p>
     <p class="risk-line"><b>Campaign Auditor anomaly trust:</b> ${num((c.agents?.campaign_auditor?.trust??0)*100)}%${c.agents?.campaign_auditor?.flags?.length?` · ${c.agents.campaign_auditor.flags.map(esc).join('; ')}`:' · no anomaly flags recorded'}</p>
     <details class="evidence-details"><summary>Evidence used</summary>${tree(c.evidence)}</details>
     <ul class="reasons">${c.reasons.map(x=>`<li>${esc(x)}</li>`).join('')}</ul>`)).join('')}
  ${card('Where the agents disagreed',p.disagreements.map(d=>`<div class="conflict"><b>${esc(d.name)} (${esc(d.creator_id)})</b>: ${esc(d.split)}${tree(d.agents)}<p>${esc(d.resolution)}</p></div>`).join('')||'No disagreements in this plan.')}
  ${card('Strongest rejected',p.rejected.map(r=>`<p><b>${esc(r.name)}</b> (${esc(r.creator_id)}): ${esc(r.reason)}</p>`).join(''))}`;
  renderApproval(approved);
}
function renderApproval(a){
  const el=$('#approval'); if(!el)return;
  el.innerHTML=a?`<div class="approved-box">Approved ${esc(a.at)}. ${esc(a.note)}</div>`
    :'<span>This is a recommendation. Nothing is spent until a person approves.</span><button class="btn primary" id="approveBtn">Approve plan</button>';
  if(!a)$('#approveBtn').onclick=async()=>{
    el.querySelector('.approval-error')?.remove();
    const button=$('#approveBtn');
    button.disabled=true;
    try{
      renderApproval((await api('/api/approve',{})).approved);
      $('#buildStatus').textContent='Approval recorded. No payment was made.';
    }catch(x){
      button.insertAdjacentHTML('afterend',`<span class="approval-error" role="alert">${esc(x.message)}</span>`);
      button.disabled=false;
    }
  };
}
function say(text,who){
  const d=document.createElement('div'); d.className='msg '+who; d.textContent=text;
  $('#chatLog').append(d); $('#chatLog').scrollTop=1e9;
}
function revealPlanOnMobile(){
  if(!window.matchMedia('(max-width: 980px)').matches)return;
  const reduced=window.matchMedia('(prefers-reduced-motion: reduce)').matches;
  $('#tab-plan').scrollIntoView({behavior:reduced?'auto':'smooth',block:'start'});
}
async function build(reveal=false){
  const budgetInput=$('#budgetInput');
  if(!budgetInput.reportValidity())return;
  if(reveal)showPlanTab();
  const b=$('#buildBtn'); b.disabled=true; b.textContent='Building…';
  $('#buildStatus').textContent='Building a plan from the available evidence.';
  try{
    const d=await api('/api/plan',{brief_text:$('#briefText').value,budget:$('#budgetInput').value});
    renderChips(d.brief); renderPlan(d.plan,d.approved,d.meta);
    $('#buildStatus').textContent='Plan ready. Review estimates and risk before approval.';
    if(reveal)revealPlanOnMobile();
  }catch(x){
    $('#tab-plan').innerHTML=`<div class="error-box" role="alert">${esc(x.message)}</div>`;
    $('#buildStatus').textContent='Could not build the plan. '+x.message;
    if(reveal)revealPlanOnMobile();
  }
  b.disabled=false; b.textContent='Build spending plan';
}
async function ask(message){
  say(message,'manager user');
  try{
    let d;
    try{d=await api('/api/chat',{message});}
    catch(x){
      if(x.message!=='Build a plan first.')throw x;
      await build(); // a restarted server has no plan yet: rebuild, then ask again
      d=await api('/api/chat',{message});
    }
    say(d.reply,'assistant bot');
    if(d.changed){renderChips(d.brief);renderPlan(d.plan,d.approved,d.state?.plan_meta);$('#budgetInput').value=d.budget;showPlanTab();revealPlanOnMobile();}
  }catch(x){say(x.message,'assistant bot');}
}
const chips=(box,items,fn)=>items.forEach(([label,value])=>{
  const b=document.createElement('button'); b.type='button'; b.className='sample chip'; b.textContent=label;
  b.onclick=()=>fn(value); $(box).append(b);
});
$('#buildBtn').onclick=()=>build(true);
$('#chatForm').onsubmit=e=>{e.preventDefault();const v=$('#chatInput').value.trim();if(v){$('#chatInput').value='';ask(v);}};
const tabButtons=[...document.querySelectorAll('[role="tab"]')];
function activateTab(t){
  tabButtons.forEach(x=>{
    const active=x===t;
    x.classList.toggle('active',active);
    x.setAttribute('aria-selected',String(active));
    x.tabIndex=active?0:-1;
  });
  document.querySelectorAll('[role="tabpanel"]').forEach(x=>{
    x.classList.toggle('hidden',x.id!==t.getAttribute('aria-controls'));
  });
}
function showPlanTab(){
  const planTab=tabButtons.find(t=>t.getAttribute('aria-controls')==='tab-plan');
  if(planTab)activateTab(planTab);
}
tabButtons.forEach((t,i)=>{
  t.onclick=()=>activateTab(t);
  t.onkeydown=e=>{
    let next;
    if(e.key==='ArrowRight')next=(i+1)%tabButtons.length;
    else if(e.key==='ArrowLeft')next=(i+tabButtons.length-1)%tabButtons.length;
    else if(e.key==='Home')next=0;
    else if(e.key==='End')next=tabButtons.length-1;
    else return;
    e.preventDefault();
    tabButtons[next].focus();
    activateTab(tabButtons[next]);
  };
});
(async()=>{
  const m=await api('/api/meta');
  const dataset=m.dataset_meta||{};
  $('#dataNotice').innerHTML=dataset.source==='YouNiverse'
    ?`<strong>Historical English-only data:</strong> YouNiverse, ${esc(dataset.collection_date||'collection date unavailable')} snapshot; publisher license CC BY 4.0. We do not have authorization from YouTube itself. Content risk is unscored; review original sources before acting.`
    :'<strong>Synthetic demonstration data:</strong> benchmark results do not establish performance on real creators.';
  const riskStatus=m.train_metrics?.content_classifier?.status==='unavailable'||m.dataset_meta?.risk_labels_available===false
    ?'Content risk unscored · review before approval'
    :m.train_metrics?.content_classifier?.status==='evaluated'?'Content risk classifier available':'Content risk status unknown';
  $('#topBadges').innerHTML=['Plan date '+m.plan_date,m.llm_mode==='llm'?'Language model on':'Rules fallback · no key',riskStatus].map(x=>`<span class="badge">${esc(x)}</span>`).join('');
  chips('#sampleRow',m.samples.map(s=>[s.name,s.text]),v=>$('#briefText').value=v);
  chips('#chatSuggest',['Where do the agents disagree?','What would change the plan?','Cut the budget to ₹6,00,000'].map(x=>[x,x]),ask);
  $('#tab-results').innerHTML=renderResults(m.results||{});
  $('#tab-data').innerHTML=fold({dataset:dataset,split:m.split,limits:m.constraints,rate_card:m.rate_card});
  const saved=await api('/api/state');
  if(saved.plan){
    $('#briefText').value=saved.brief?.brief_text||m.samples[0].text;
    $('#budgetInput').value=saved.budget;
    renderChips(saved.brief);
    renderPlan(saved.plan,saved.approved,saved.plan_meta);
    (saved.history||[]).forEach(item=>say(item.text,item.role==='manager'?'manager user':'assistant bot'));
  }else{
    $('#briefText').value=m.samples[0].text;
    build();
  }
})().catch(x=>$('#tab-plan').innerHTML=`<div class="error-box">${esc(x.message)}</div>`);
