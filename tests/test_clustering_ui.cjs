// Testa o comportamento do script real com DOM e respostas HTTP simulados.
// Execução: node tests/test_clustering_ui.cjs (sem dependências adicionais).
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');
const html = fs.readFileSync(path.join(__dirname, '../templates/clustering.html'), 'utf8');
const indexHtml = fs.readFileSync(path.join(__dirname, '../templates/index.html'), 'utf8');
const shortcutHtml = [...indexHtml.matchAll(/<button\b[^>]*id="cl-part-[123]"[^>]*>[\s\S]*?<\/button>/g)].map(m=>m[0]).join('');
const script = html.match(/<script>([\s\S]*?)<\/script>/)[1];
const metrics = {PTS:'Pontos', REB:'Rebotes', AST:'Assistências', STL:'Roubos', BLK:'Tocos', PF:'Faltas', FG3M:'Cestas de três'};
const algorithms = {kmeans:'K-Means', hierarchical:'Hierárquico', dbscan:'DBSCAN', gmm:'GMM', spectral:'Spectral'};
const scopes = {group:'Lakers e Nuggets', games:'Todas as partidas', teams:'Perfis médios'};
const tick = () => new Promise(resolve => setImmediate(resolve));

function report(scope='group', algorithm='kmeans', noise=false) {
  const rows = Array.from({length:60}, (_,i)=>({team:i%2?'Denver Nuggets':'Los Angeles Lakers', cluster:noise?-1:i%3,
    games:1, date:'2026-03-01', id:String(i), matchup:'LAL vs. DEN', confidence:.9,
    ...Object.fromEntries(Object.keys(metrics).map((m,j)=>[m,100-j*10+i%7]))}));
  const ids = noise?[-1]:[0,1,2];
  const means = Object.fromEntries(Object.keys(metrics).map((m,j)=>[m,100-j*10]));
  const profiles = ids.map(cluster=>({cluster,size:rows.filter(r=>r.cluster===cluster).length,means,
    standardized:Object.fromEntries(Object.keys(metrics).map(m=>[m,cluster*.1])),balance_distance:.2,
    teams:{'Los Angeles Lakers':10,'Denver Nuggets':10}}));
  return {algorithm,name:algorithms[algorithm],k:algorithm==='dbscan'?null:3,eps:1.5,min_samples:5,
    clusters:noise?0:3,noise:noise?60:0,silhouette:noise?null:.15,coverage:noise?0:1,
    metadata:{scope,scope_label:scopes[scope],observations:60,games:60,teams:['Denver Nuggets','Los Angeles Lakers'],
      unit:'registros',start:'2026-01-01',end:'2026-03-01',excluded:0,invalid_dates:0,means,scales:means},
    params:{n_clusters:3},warnings:[],profiles,rows,interpretation:['Análise dos grupos.'],
    highlights:Object.fromEntries(Object.keys(metrics).map(m=>[m,noise?[]:[2]])),balanced:noise?[]:[0],balanced_distance:noise?null:.2,
    pts_ast_correlation:.6,rebound_without_high_points:['Denver Nuggets'],timeline:[],
    team_profiles:['Denver Nuggets','Los Angeles Lakers'].map(team=>({team,games:30,means,distribution:{0:10,1:10,2:10},pts_ast_correlation:.6,
      nearest:[{team:team==='Denver Nuggets'?'Los Angeles Lakers':'Denver Nuggets',distance:.3}],offensive_nearest:[]}))};
}
function comparison(scope) {
  const configurations=Object.keys(algorithms).flatMap(algorithm=>[2,3,4].map(k=>({algorithm,name:algorithms[algorithm],k:algorithm==='dbscan'?null:k,eps:1.5,min_samples:5,clusters:k,silhouette:.15,coverage:1,noise:0,warnings:[]})));
  return {scope,configurations,best:configurations[0],recommendations:[],agreement:[],criterion:'Mesmo recorte.'};
}

function harness() {
  const elements = new Map(), plots = new Map(), pending = [];
  let defer=false, failComparison=false, noise=false;
  class Element {
    constructor(id,tag='',attrs='') {this.id=id;this.tag=tag;this.attrs=attrs;this.hidden=/\bhidden\b/.test(attrs);this.value=(attrs.match(/value="([^"]*)"/)||[])[1]||'';this.textContent='';this.dataset={};this.listeners={};this.options=[];this.buttons=[];this.classList={add(){}};}
    set innerHTML(value) {
      this.content=value;
      if(this.tag==='select') {this.options=[...value.matchAll(/<option([^>]*)>([^<]*)<\/option>/g)].map(m=>({value:(m[1].match(/value="([^"]*)"/)||[])[1]??m[2],textContent:m[2],selected:m[1].includes('selected')}));this.value=(this.options.find(o=>o.selected)||this.options[0]||{}).value||'';}
      this.buttons=[...value.matchAll(/<button([^>]*)>/g)].map(m=>{const id=(m[1].match(/id="([^"]*)"/)||[])[1];const b=new Element(id,'button',m[1]);const config=m[1].match(/data-config="([^"]*)"/);if(config)b.dataset.config=config[1];if(id)elements.set(id,b);return b;});
    }
    get innerHTML(){return this.content||'';}
    get selectedOptions(){return this.options.filter(o=>o.value===String(this.value));}
    addEventListener(name,fn){(this.listeners[name]??=[]).push(fn);}
    async dispatch(name){await Promise.all((this.listeners[name]||[]).map(fn=>fn()));await tick();}
    querySelectorAll(){return this.buttons;}
    setAttribute(key,value){this[key]=value;}
    checkValidity(){if(this.tag!=='input'||!this.attrs.includes('type="number"'))return true;const min=Number((this.attrs.match(/min="([^"]*)"/)||[])[1]),max=Number((this.attrs.match(/max="([^"]*)"/)||[])[1]);return this.value!==''&&Number.isFinite(Number(this.value))&&Number(this.value)>=min&&Number(this.value)<=max&&(this.id!=='cl-min'||Number.isInteger(Number(this.value)));}
    scrollIntoView(){this.scrolled=true;}
    focus(){this.focused=true;}
  }
  for(const m of (html+shortcutHtml).matchAll(/<([a-z]+)([^>]*\bid="([^"]+)"[^>]*)>/g))elements.set(m[3],new Element(m[3],m[1],m[2]));
  for(const m of html.matchAll(/<select[^>]*id="([^"]+)"[^>]*>([\s\S]*?)<\/select>/g))elements.get(m[1]).innerHTML=m[2];
  const fetch=async url=>{
    const parsed=new URL(url,'http://localhost'),scope=parsed.searchParams.get('scope')||'group',algorithm=parsed.searchParams.get('algorithm')||'kmeans';
    const isComparison=parsed.pathname.endsWith('/comparison');
    const result=parsed.pathname.endsWith('/options')?{algorithms,scopes,metrics}:isComparison?comparison(scope):report(scope,algorithm,noise);
    const response={ok:!(isComparison&&failComparison),status:500,json:async()=>isComparison&&failComparison?{error:'Falha simulada'}:result};
    if(defer&&!parsed.pathname.endsWith('/options'))return new Promise(resolve=>pending.push({url,resolve:()=>resolve(response)}));
    return response;
  };
  const Plotly={react:async(id,traces,layout)=>{plots.set(id,{traces,layout});}};
  const context={document:{getElementById:id=>{assert(elements.has(id),`Elemento inexistente: ${id}`);return elements.get(id);}},
    window:{Plotly,innerWidth:1200,matchMedia:()=>({matches:false})},Plotly,fetch,URLSearchParams,AbortController,console};
  vm.runInNewContext(script,context,{filename:'clustering.html'});
  return {get:id=>elements.get('cl-'+id),plots,pending,setDeferred:v=>{defer=v;},setFailure:v=>{failComparison=v;},setNoise:v=>{noise=v;}};
}

async function run() {
  const h=harness();await tick();await tick();
  assert.equal(h.get('result').hidden,false);
  assert.equal(h.get('comparison-result').hidden,false);
  assert.equal(h.get('part-1')['aria-pressed'],'true');
  for(const part of [1,2,3])assert.equal(h.get('part-'+part).disabled,false);
  for(const name of ['scatter','box','radar','hist','line','count','k-chart','dbscan-chart'])assert(h.plots.has('cl-'+name),name);
  assert.equal((h.get('records').innerHTML.match(/<tr>/g)||[]).length,26);
  await h.get('next').dispatch('click');assert.match(h.get('record-count').textContent,/26–50/);
  h.get('search').value='inexistente';await h.get('search').dispatch('input');assert.match(h.get('record-count').textContent,/0 registros/);
  h.get('search').value='lakers';await h.get('search').dispatch('input');assert.match(h.get('record-count').textContent,/de 30 registros/);
  h.get('record-cluster').value='1';await h.get('record-cluster').dispatch('change');assert.match(h.get('record-count').textContent,/de 10 registros/);
  await h.get('reset').dispatch('click');await tick();assert.equal(h.get('search').value,'');
  h.get('team').value='Denver Nuggets';await h.get('team').dispatch('change');
  assert.equal(h.plots.get('cl-scatter').traces.reduce((n,t)=>n+t.y.length,0),30);
  h.get('metric').value='REB';await h.get('metric').dispatch('change');
  assert.match(h.plots.get('cl-box').layout.title.text,/Rebotes/);
  await h.get('open-best').dispatch('click');await tick();assert.equal(h.get('k').value,2);
  await h.get('reset').dispatch('click');await tick();

  // Atalhos aplicam o recorte, limpam filtros antigos e mantêm a edição manual.
  h.get('team').value='Denver Nuggets';h.get('search').value='inexistente';h.get('eps').value='';
  await h.get('part-2').dispatch('click');
  assert.equal(h.get('scope').value,'group');assert.equal(h.get('algorithm').value,'hierarchical');
  assert.equal(h.get('search').value,'');assert.equal(h.get('team').value,'');assert.equal(h.get('eps').value,'1.5');
  assert.equal(h.get('part-2')['aria-pressed'],'true');assert.equal(h.get('title').focused,true);
  h.get('algorithm').value='spectral';await h.get('algorithm').dispatch('change');
  await h.get('part-3').dispatch('click');
  assert.equal(h.get('scope').value,'teams');assert.equal(h.get('algorithm').value,'spectral');assert.equal(h.get('part-3')['aria-pressed'],'true');
  h.get('scope').value='games';await h.get('scope').dispatch('change');assert.equal(h.get('part-3')['aria-pressed'],'true');
  await h.get('part-1').dispatch('click');
  assert.equal(h.get('scope').value,'group');assert.equal(h.get('algorithm').value,'kmeans');assert.equal(h.get('part-1')['aria-pressed'],'true');

  // Voltar ao recorte armazenado deve restaurar a comparação imediatamente.
  h.setDeferred(true);h.get('scope').value='teams';const away=h.get('scope').dispatch('change');await tick();
  assert.equal(h.get('comparison-result').hidden,true);
  h.get('scope').value='group';const back=h.get('scope').dispatch('change');await tick();
  assert.equal(h.get('comparison-result').hidden,false);
  const requests=h.pending.splice(0);requests.filter(r=>r.url.includes('scope=group')).forEach(r=>r.resolve());await back;
  requests.filter(r=>r.url.includes('scope=teams')).forEach(r=>r.resolve());await away;
  assert.match(h.get('data-note').textContent,/Lakers e Nuggets/); // Resposta atrasada não substitui a atual.
  h.setDeferred(false);
  h.get('scope').value='teams';await h.get('scope').dispatch('change');
  assert.equal(h.get('game-count').hidden,false);assert(h.plots.has('cl-game-count'));

  // Falha na comparação continua oferecendo nova tentativa após o relatório chegar.
  h.setFailure(true);h.get('scope').value='games';await h.get('scope').dispatch('change');
  assert.equal(h.get('retry').hidden,false);assert.equal(h.get('comparison-result').hidden,true);
  h.setFailure(false);await h.get('retry').dispatch('click');assert.equal(h.get('comparison-result').hidden,false);
  h.get('algorithm').value='dbscan';h.setNoise(true);await h.get('algorithm').dispatch('change');
  assert.equal(h.get('k-label').hidden,true);assert.equal(h.get('eps-label').hidden,false);assert.match(h.get('highlights').innerHTML,/Sem grupo/);
  h.get('eps').value='';await h.get('eps').dispatch('change');assert.equal(h.get('status').dataset.state,'error');assert.equal(h.get('result').hidden,true);
  return 'Interações verificadas: atalhos das três partes, edição manual, gráficos, paginação, busca, reset, troca rápida de recortes, resposta atrasada, recuperação de falha e DBSCAN sem grupos.';
}
module.exports=run;
if(require.main===module)run().then(console.log).catch(error=>{console.error(error);process.exitCode=1;});
