'use strict';
const el = id => document.getElementById(id);
const state = {file:null, data:null, order:[], page:0, revision:0, timer:null, request:null};
const number = new Intl.NumberFormat('en', {maximumFractionDigits:5});
const format = n => number.format(n);
const safe = s => s.replaceAll('&','&amp;').replaceAll('<','&lt;').replaceAll('>','&gt;');

function settings() {
  el('percent').textContent = (el('rate').value / 10).toFixed(1) + '%';
  el('count').textContent = el('trees').value;
}

function message(text, error=false) {
  el('status').hidden = !text;
  el('status').className = error ? 'error' : '';
  el('status').textContent = text;
  el('export').disabled = Boolean(text);
}

function selectSource(file) {
  state.file = file;
  const sample = el('example').value;
  if (file) el('example').value = '';
  el('filename').textContent = file ? file.name : '';
  el('download').hidden = Boolean(file);
  el('download').href = '/examples/' + sample;
  el('features').replaceChildren();
  el('clean').textContent = '';
  el('results').hidden = true;
  queue(0);
}

// Cancel obsolete requests and debounce slider movement before a new fit.
function queue(delay=350) {
  settings();
  clearTimeout(state.timer);
  state.request?.abort();
  const revision = ++state.revision;
  message('Analyzing observations…');
  state.timer = setTimeout(() => detect(revision), delay);
}

async function detect(revision) {
  const controller = new AbortController();
  state.request = controller;
  const signal = controller.signal;
  try {
    let file = state.file;
    if (!file) {
      const name = el('example').value;
      const sample = await fetch('/examples/' + name, {signal});
      if (!sample.ok) throw Error('Could not load sample.');
      file = new File([await sample.blob()], name);
      if (revision !== state.revision) return;
      state.file = file;
    }
    if (file.size >= 3*1024*1024) throw Error('Choose a CSV smaller than 3 MB.');
    const body = new FormData();
    body.append('file',file);
    body.append('contamination',el('rate').value/1000);
    body.append('estimators',el('trees').value);
    const selected = el('features').querySelectorAll(':checked');
    if (el('features').childElementCount && !selected.length) {
      throw Error('Choose at least one feature.');
    }
    selected.forEach(box=>body.append('features',box.value));
    const response = await fetch('/api/detect',{method:'POST',body,signal});
    const data = await response.json();
    if (revision !== state.revision) return;
    if (!response.ok) throw Error(data.error || 'Analysis failed.');
    state.data = data;
    state.order = data.scores.map((_,i)=>i).sort((a,b)=>data.scores[b]-data.scores[a]);
    state.page = 0;
    render(data);
    message('');
  } catch (err) {
    if (revision !== state.revision || signal.aborted) return;
    el('results').hidden = true;
    message(err.message,true);
  }
}

function render(d) {
  const n = d.labels.length;
  const flags = d.labels.filter(label=>label===-1).length;
  el('rows').textContent = format(n);
  el('flagged').textContent = format(flags);
  el('share').textContent = (100*flags/n).toFixed(1)+'%';
  el('cutoff').textContent = d.cutoff.toFixed(4);
  if (!el('features').childElementCount) {
    for (const name of d.available) {
      const label = document.createElement('label');
      const box = document.createElement('input');
      box.type = 'checkbox';
      box.value = name;
      box.checked = true;
      label.append(box,' '+name);
      el('features').append(label);
    }
  }
  el('clean').textContent = d.imputed+' missing values filled with medians.' +
    (d.ignored.length ? ' Skipped text or constant fields including '+d.ignored.join(', ')+'.' : '');
  for (const id of ['x','y']) {
    const axis = el(id);
    const before = axis.value;
    axis.replaceChildren(...d.features.map((name,i)=>new Option(name,String(i))));
    axis.add(new Option(id==='x'?'Row number':'Anomaly score','-1'));
    axis.value = before!=='' && Number(before)<d.features.length ? before :
      id==='x'?'0':d.features.length>1?'1':'-1';
  }
  el('results').hidden = false;
  el('caption').textContent = 'Scored on '+d.features.length+' feature(s). Axes only change the view. Higher scores indicate more unusual rows.';
  plot();
  table();
}

function plot() {
  const d = state.data;
  const x = Number(el('x').value), y = Number(el('y').value);
  const traces = [1,-1].map(label=>{
    const flagged = label===-1;
    const ids = state.order.filter(i=>d.labels[i]===label);
    return {
      type:'scatter', mode:'markers', name:flagged?'Anomaly':'Typical',
      x:ids.map(i=>x<0?i+1:d.values[i][x]),
      y:ids.map(i=>y<0?d.scores[i]:d.values[i][y]),
      customdata:ids.map(i=>[i+1,d.scores[i]]),
      marker:{color:flagged?'#ed5726':'#108f83',opacity:flagged ? .93 : .57,
        symbol:flagged?'diamond':'circle',size:flagged?10:7,line:{color:'white',width:.6}},
      hovertemplate:'Row %{customdata[0]}<br>X %{x}<br>Y %{y}<br>Score %{customdata[1]:.5f}<extra>%{fullData.name}</extra>'
    };
  });
  const axis = id=>({gridcolor:'#e6edeb',zeroline:false,automargin:true,nticks:6,
    title:{text:safe(el(id).selectedOptions[0].text.slice(0,32)),font:{size:12}}});
  Plotly.react('plot',traces,{width:el('plot').clientWidth,height:el('plot').clientHeight,showlegend:false,margin:{t:32,r:18,b:50,l:60},
    font:{family:'system-ui',color:'#496764',size:11},xaxis:axis('x'),yaxis:axis('y')},
    {responsive:false,displaylogo:false,modeBarButtonsToRemove:['lasso2d','select2d','autoScale2d']});
}

function table() {
  const d = state.data, filter = Number(el('filter').value);
  const rows = state.order.filter(i=>!filter || d.labels[i]===filter);
  const start = state.page*8;
  function appendRow(parent,tag,values,flag=false) {
    const tr = document.createElement('tr');
    if (flag) tr.className='flag';
    for (const text of values) {
      const cell = document.createElement(tag);
      cell.textContent = text;
      tr.append(cell);
    }
    el(parent).append(tr);
  }
  el('head').replaceChildren();
  el('body').replaceChildren();
  appendRow('head','th',['Row','Score',...d.features,'Result']);
  for (const i of rows.slice(start,start+8)) {
    const flag = d.labels[i]===-1;
    appendRow('body','td',[i+1,d.scores[i].toFixed(5),...d.values[i].map(format),
      flag?'Anomaly':'Typical'],flag);
  }
  el('range').textContent = rows.length ? (start+1)+'–'+Math.min(start+8,rows.length)+' of '+format(rows.length) : 'No matches at these settings.';
  el('prev').disabled = !start;
  el('next').disabled = start+8>=rows.length;
}

function exportScores() {
  const d = state.data;
  const missing = new Set(d.imputed_rows);
  const header = s=>'"'+(/^[=+@-]/.test(s)?"'":'')+s.replaceAll('"','""')+'"';
  const lines = [['row','anomaly_score','label','imputed',...d.features.map(n=>'feature_'+n)].map(header).join(',')];
  d.values.forEach((values,i)=>lines.push([i+1,d.scores[i],d.labels[i],Number(missing.has(i+1)),...values].join(',')));
  const link = document.createElement('a');
  link.href = URL.createObjectURL(new Blob([lines.join('\r\n')],{type:'text/csv'}));
  link.download = 'anomaly_scores.csv';
  link.click();
  setTimeout(()=>URL.revokeObjectURL(link.href),2000);
}

el('example').onchange=()=>selectSource(null);
el('file').onchange=e=>{if(e.target.files.length) selectSource(e.target.files[0]);e.target.value=''};
el('drop').ondragover=e=>{e.preventDefault();el('drop').classList.add('over')};
el('drop').ondragleave=()=>el('drop').classList.remove('over');
el('drop').ondrop=e=>{
  e.preventDefault();
  el('drop').classList.remove('over');
  if(e.dataTransfer.files.length) selectSource(e.dataTransfer.files[0]);
};
for(const id of ['rate','trees','features']) el(id).oninput=()=>queue();
for(const id of ['x','y']) el(id).onchange=plot;
el('reset').onclick=()=>{
  el('rate').value=50;el('trees').value=100;
  el('features').querySelectorAll('input').forEach(box=>box.checked=true);
  queue(0);
};
el('filter').onchange=()=>{state.page=0;table()};
el('next').onclick=()=>{state.page++;table()};
el('prev').onclick=()=>{state.page--;table()};
el('export').onclick=exportScores;
el('help').onclick=()=>el('guide').showModal();
selectSource(null);
new ResizeObserver(()=>{
  if (state.data && el('plot').clientWidth && !el('results').hidden) plot();
}).observe(el('plot'));
