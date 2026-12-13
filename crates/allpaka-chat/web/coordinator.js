/* A separate view on the existing Swarm settings. Workers never supply
 * markup or addresses to the application. Only the local API resolves them. */
const StudioCoordinator=(()=>{
  const machines=new Map(), rows=new WeakMap();
  let discovery=null, refreshTimer=null, watching=false;
  const joinedRoute=worker=>worker?.endsWith('.joined.allpaka.invalid');
  const selectOption=(value,text)=>{const item=node('option',text);item.value=value;return item;};
  const kind={question:'Вопрос',answer:'Ответ',revision:'Вывод'};
  const os={macos:'macOS',windows:'Windows',linux:'Linux'};
  function location(worker,provider='local',name=''){
    if(name)return name;
    if(!worker)return provider&&provider!=='local'?providerName(provider):'Этот компьютер';
    const machine=machines.get(worker);
    if(machine)return machine.name;
    try{
      const host=new URL(worker).hostname;
      return host.endsWith('.allpaka.invalid')?'Узел '+host.slice(0,8):new URL(worker).host;
    }catch{return 'Проверьте адрес';}
  }
  function labelled(text,input,cls=''){
    const label=node('label',undefined,cls);
    label.append(node('span',text),input);
    return label;
  }
  function persistable(swarm){
    return {...swarm,members:swarm.members.map(m=>{
      const copy={...m};
      if(!m.worker)return copy;
      let origin='';
      try{
        const u=new URL(m.worker);
        if(/^https?:$/.test(u.protocol)&&!u.username&&!u.password&&!u.search&&!u.hash&&u.pathname==='/')origin=u.origin;
      }catch{}
      if(!origin||joinedRoute(origin)){
        copy.worker_name=m.worker_name||'Укажите компьютер';
        copy.worker='';copy.worker_project='';copy.model_only=true;
      }else copy.worker=origin;
      return copy;
    })};
  }
  function missingRoute(){
    for(const row of swarmPanel().children){
      if(!row.querySelector('.coord-computer').hidden&&!row.querySelector('[data-swarm=worker_name]').value.trim())return 'Укажите имя компьютера в Координаторе.';
      if(!row.querySelector('.coord-address').hidden&&!row.querySelector('[data-swarm=worker]').value.trim())return 'Укажите доверенный адрес в Координаторе.';
    }
    return '';
  }
  // A saved name is a selector, never a network address. Wait for all
  // matching clients before choosing one, regardless of their probe order.
  function namedRoute(name,model){
    const peers=[...machines.values()].filter(m=>m.joined&&m.name.toLowerCase()===name.toLowerCase());
    if(!peers.length)return {warning:name+' офлайн. Подключите компьютер или выберите другую команду.'};
    if(peers.some(m=>m.loading))return {warning:'Проверяю модели на '+name+'…'};
    if(peers.some(m=>!m.info?.catalog_available))return {warning:'Не удалось проверить модели на '+name+'. Откройте Координатор.'};
    const matches=peers.filter(m=>m.info.models.includes(model));
    if(!matches.length)return {warning:'На '+name+' нет запущенной модели '+model+'.'};
    if(matches.length>1)return {warning:'Несколько компьютеров с именем '+name+'. Выберите один в Координаторе.'};
    return {worker:matches[0].worker};
  }
  function unavailable(swarm){
    const route=missingRoute();
    if(route)return route;
    for(const m of swarm.members){
      if(!m.worker&&m.worker_name)return namedRoute(m.worker_name,m.model).warning||'Подтвердите выбор компьютера в Координаторе.';
      if(joinedRoute(m.worker)){
        const peer=machines.get(m.worker),name=m.worker_name||m.label;
        if(!peer)return name+' офлайн. Откройте Координатор.';
        if(peer.loading)return 'Проверяю модели на '+name+'…';
        if(!peer.info?.catalog_available)return 'Не удалось проверить модели на '+name+'. Откройте Координатор.';
        if(!peer.info.models.includes(m.model))return 'На '+name+' нет запущенной модели '+m.model+'.';
      }
      if(!m.worker&&m.provider){
        const p=providerList().find(p=>p.id===m.provider);
        if(!p)return 'Участник «'+m.label+'» недоступен. Выберите другую команду или одну модель.';
        if(!p.configured)return 'Подключите '+p.name+' в Координаторе.';
      }
    }
    if(!swarm.synthesis_member&&swarm.synthesis_provider){
      const p=providerList().find(p=>p.id===swarm.synthesis_provider);
      if(!p?.configured)return 'Подключите '+(p?.name||swarm.synthesis_provider)+' для итогового ответа.';
    }
    return '';
  }
  function member(row,fields,readProject,savedName){
    const {label,role,provider,model,worker,workerProject,remove,choices}=fields;
    const route=node('select'),models=node('datalist'),projects=node('datalist');
    const computer=node('input');computer.dataset.swarm='worker_name';computer.value=savedName;
    computer.maxLength=80;computer.placeholder='Имя компьютера';
    const named=labelled('Имя компьютера',computer,'coord-computer');
    models.id=choices.id+'-models';projects.id=choices.id+'-projects';
    model.setAttribute('list',models.id);
    workerProject.setAttribute('list',projects.id);
    workerProject.placeholder='как у сессии';
    worker.placeholder='https://имя:порт';
    remove.setAttribute('aria-label','Убрать агента');
    route.setAttribute('aria-label','Компьютер агента');
    const status=node('small','','coord-route-status');
    status.setAttribute('role','status');
    const probe=node('button','Проверить','coord-probe');probe.type='button';
    const other=labelled('Доверенный адрес',worker,'coord-address');
    const project=labelled('Проект узла',workerProject,'coord-project');
    const head=node('div',undefined,'coord-row-head');
    head.append(labelled('Имя',label),labelled('Роль',role),remove);
    const connection=node('div',undefined,'coord-connection');
    connection.append(labelled('Компьютер',route),labelled('Провайдер',provider),labelled('Модель',model));
    const advanced=node('div',undefined,'coord-advanced');
    advanced.append(other,named,project);
    const read=node('input');read.type='checkbox';read.checked=readProject;read.dataset.swarm='read';
    read.onchange=()=>{updateSwarmCost();savePrefs();};
    const access=labelled('Читать файлы проекта',read,'coord-access');
    const line=node('div',undefined,'coord-row-status');line.append(access,status,probe);
    row.append(head,connection,advanced,line,choices,models,projects);
    let operation=0, custom=!!worker.value&&!worker.value.includes('.allpaka.invalid');
    let byName=!!savedName&&(!worker.value||joinedRoute(worker.value)&&!machines.has(worker.value)),planned=byName;
    function resolve(){
      if(!byName)return;
      worker.value=namedRoute(computer.value.trim(),model.value.trim()).worker||'';
      planned=!worker.value;
    }
    function display(){
      const active=worker.value.trim();
      const options=[selectOption('','Этот компьютер')];
      for(const machine of machines.values()){
        if(machine.worker)options.push(selectOption(machine.worker,machine.name+' · '+machine.address));
      }
      if(active&&!custom&&!machines.has(active))options.push(selectOption(active,location(active,provider.value,computer.value)+' · офлайн'));
      route.replaceChildren(...options,selectOption('named',planned&&computer.value?computer.value+' · по имени':'По имени…'),selectOption('manual','Указать адрес…'));
      route.value=custom?'manual':planned?'named':active;
      const joined=joinedRoute(active);
      provider.readOnly=joined||planned;
      if(joined||planned){read.checked=false;provider.value='local';workerProject.value='';}
      access.hidden=joined||planned;
      other.hidden=!custom;named.hidden=!planned;project.hidden=joined||(!active&&!custom);
      advanced.hidden=other.hidden&&project.hidden&&named.hidden;
    }
    function bind(info){
      const available=worker.value?info?.providers||[]:providerList().map(p=>p.id);
      choices.replaceChildren(...available.map(id=>selectOption(id,id)));
      models.replaceChildren(...(info?.models||[]).map(id=>selectOption(id,id)));
      projects.replaceChildren(...(info?.projects||[]).map(id=>selectOption(id,id)));
      const wanted=workerProject.value.trim()||$('project').value||'default';
      const missingProject=read.checked&&worker.value&&info&&!info.projects.includes(wanted);
      let warning='';
      if(planned)warning=computer.value?namedRoute(computer.value.trim(),model.value.trim()).warning:'Укажите имя компьютера';
      else if(!worker.value&&provider.value&&!providerList().some(p=>p.id===provider.value))warning='Провайдер недоступен';
      else if(!worker.value&&provider.value&&!providerList().some(p=>p.id===provider.value&&p.configured))warning='Подключите API';
      else if(missingProject)warning='Нет проекта '+wanted+' на узле';
      else if(info&&!info.providers.includes(provider.value.trim()))warning='Выберите провайдера на этом узле';
      else if(info&&!info.catalog_available)warning='Нет доступа к каталогу моделей';
      else if(info&&model.value.trim()&&!info.models.includes(model.value.trim()))warning='Модель не найдена в каталоге';
      else if(info&&model.value.trim())status.textContent='Модель в каталоге';
      else if(info)status.textContent='Моделей в каталоге — '+info.models.length;
      else status.textContent=worker.value?'Проверьте доступность узла':provider.value!=='local'?providerName(provider.value):'Можно выбрать модель из списка';
      if(warning)status.textContent=warning;
      status.dataset.state=warning?'warn':info?'ok':'';
    }
    const currentInfo=()=>!planned&&!custom&&provider.value.trim()==='local'?machines.get(worker.value)?.info:null;
    const changed=()=>{operation++;probe.disabled=false;bind(currentInfo());updateSwarmCost();savePrefs();};
    function assign(machine,id,source='local'){
      custom=false;byName=planned=false;read.checked=false;worker.value=machine.worker;
      computer.value=machine.worker?machine.name:'';provider.value=source;model.value=id;
      workerProject.value=machine.worker?(machine.info?.projects.includes('default')?'default':machine.info?.projects[0]||''):'';
      display();changed();
    }
    rows.set(row,{display,assign,refresh:()=>{resolve();display();if(!probe.disabled)bind(currentInfo());}});
    resolve();display();bind(currentInfo());
    route.onchange=()=>{
      custom=route.value==='manual';byName=planned=route.value==='named';
      computer.value='';
      if(custom||planned){
        worker.value='';workerProject.value='';display();changed();(planned?computer:worker).focus();return;
      }
      const machine=machines.get(route.value);
      if(machine){
        const ids=machine.info?.models||[];
        assign(machine,ids.includes(model.value)?model.value:ids.length===1?ids[0]:'');
      }else{worker.value=route.value;workerProject.value='';display();changed();}
    };
    for(const field of [worker,workerProject,model,provider,computer])field.oninput=field.onchange=changed;
    computer.onchange=model.onchange=()=>{resolve();display();changed();};
    probe.onclick=async()=>{
      const id=++operation;
      if(planned){await refresh();return;}
      if(custom&&!worker.value.trim()){worker.focus();status.textContent='Введите доверенный адрес';return;}
      status.dataset.state='';status.textContent='Проверяю подключение…';probe.disabled=true;
      try{
        const result=await api('swarm/probe',{worker:worker.value.trim(),provider:provider.value.trim()});
        if(operation===id)bind(result);
      }catch(err){
        if(operation===id){status.textContent=err.message;status.dataset.state='warn';}
      }finally{if(operation===id)probe.disabled=false;}
    };
  }
  function synthesis(selected=$('swarm-synth-member').value){
    const select=$('swarm-synth-member');
    const members=[...swarmPanel().children];
    const labels=members.map(row=>row.querySelector('[data-swarm=label]').value.trim());
    const oldIndex=select.selectedIndex-1;
    const previous=select.value;
    const restored=selected&&!labels.includes(selected)&&previous===selected&&select.options.length===labels.length+1?labels[oldIndex]:selected;
    select.replaceChildren(selectOption('','Отдельная модель'),...labels.map(name=>selectOption(name,name||'Без имени')));
    select.value=labels.includes(restored)?restored:'';
    $('coord-merge-model').hidden=!!select.value;
  }
  function update(swarm,problems,requests,maxRequests){
    const count=swarm.members.length;
    synthesis();
    const assign=$('coord-assign'),chosen=assign.value;
    assign.replaceChildren(selectOption('','Первому свободному'),...swarm.members.map((m,i)=>selectOption(String(i),m.label||'Агент '+(i+1))),selectOption('new','Новому агенту'),selectOption('lead','Для итогового ответа'));
    if([...assign.options].some(o=>o.value===chosen))assign.value=chosen;
    const route=missingRoute();
    if(route)problems.push(route);
    $('coord-team-title').textContent='Агенты · '+count+' из 6';
    $('swarm-add-member').disabled=count>=6;
    $('swarm-fill-defaults').disabled=count>4;
    $('swarm-config').textContent='Координатор · агентов '+count+(swarm.dialogue_rounds?' · обсуждение включено':' · без обсуждения');
    $('coord-explain').textContent=swarm.dialogue_rounds?
      'Каждый задаст вопрос коллеге, ответит на встречный вопрос и уточнит свой вывод. Переписка сохранится в чате.':
      'Каждый подготовит отчёт. Итоговая модель соберёт их в один ответ.';
    const range=requests===maxRequests?String(requests):requests+'–'+maxRequests;
    const offline=unavailable(swarm);
    $('swarm-cost').textContent=problems.length?problems.join(' · '):offline||range+' запросов к моделям за полный ход';
    $('swarm-cost').classList.toggle('coord-invalid',problems.length>0||!!offline);
    $('coord-single').hidden=!offline;
    $('coord-apply').disabled=problems.length>0;
    $('team-save').disabled=problems.length>0;
    StudioTeams.sync();
  }
  function choose(machine,model,provider='local'){
    const choice=$('coord-assign').value;
    if(choice==='lead'&&!machine.worker){
      $('swarm-synth-member').value='';$('swarm-synth-provider').value=provider;
      $('swarm-synth-model').value=model;updateSwarmCost();savePrefs();return;
    }
    let row=choice?swarmPanel().children[choice]:[...swarmPanel().children].find(r=>!r.querySelector('[data-swarm=model]').value.trim());
    if(!row){
      if(swarmPanel().children.length>=6){$('coord-status').textContent='В команде уже шесть агентов. Замените модель в карточке.';return;}
      const labels=new Set(collectSwarm().members.map(m=>m.label.toLowerCase()));
      let n=1;while(labels.has('агент '+n))n++;
      row=swarmRow({label:'Агент '+n});
      swarmPanel().append(row);
    }
    rows.get(row).assign(machine,model,provider);
    if(choice==='lead'){synthesis(row.querySelector('[data-swarm=label]').value);updateSwarmCost();savePrefs();}
    row.scrollIntoView({block:'nearest'});
    row.querySelector('[data-swarm=role]').focus({preventScroll:true});
  }
  function cloudCard(p){
    const item=node('details',undefined,'coord-node coord-api');
    item.dataset.api=p.id;
    const title=node('summary',undefined,'coord-node-title');
    const badge=node('small'),state=node('i'),name=p.id==='openai'?'OpenAI / ChatGPT':'Claude / Anthropic';
    title.append(state,node('b',name),badge);item.append(title);
    function describe(){
      state.className='coord-dot '+(p.configured?'ok':'');
      badge.textContent=p.configured?'Ключ задан':'Подключить';
    }
    describe();
    const secret=node('input');
    secret.type='password';secret.autocomplete='new-password';secret.maxLength=4096;
    secret.placeholder=p.configured?'Оставить текущий ключ':p.key_env;
    item.append(labelled('Ключ API',secret));
    const workspace=node('input');
    if(p.id==='anthropic'){
      workspace.value=p.workspace_id||'';workspace.placeholder='wrkspc_…';workspace.maxLength=200;
      workspace.autocomplete='off';item.append(labelled('Workspace ID, если требуется',workspace));
    }
    const persist=node('input');persist.type='checkbox';persist.checked=!!p.saved;
    if(config.credential_storage)item.append(labelled('Хранить ключ в системе',persist,'coord-access'));
    const load=node('button','Подключить и получить модели','coord-api-load');load.type='button';
    const status=node('p',p.key_error||'Проверка каталога без генерации ответа.','muted');
    status.setAttribute('role','status');
    const options=node('datalist');options.id='coord-catalog-'+p.id;
    const model=node('input');model.autocomplete='off';model.maxLength=200;
    model.setAttribute('list',options.id);model.placeholder='Выберите или введите Model ID';
    const assign=node('button','Назначить модель','coord-api-assign');assign.type='button';
    const update=()=>{assign.disabled=!p.configured||!model.value.trim()||load.disabled;};
    model.oninput=model.onchange=update;update();
    assign.onclick=()=>choose({worker:''},model.value.trim(),p.id);
    item.append(load,status,labelled('Модель',model),options,assign);
    item.addEventListener('toggle',()=>{if(!item.open)secret.value='';});
    load.onclick=async()=>{
      if(!p.configured&&!secret.value.trim()){status.textContent='Введите ключ API';secret.focus();return;}
      if(p.saved&&!persist.checked&&!confirm('Убрать сохранённый ключ '+name+' из системного хранилища и оставить его только в памяти?'))return;
      load.disabled=true;update();status.textContent='Проверяю каталог…';
      try{
        const workspaceChanged=p.id==='anthropic'&&workspace.value.trim()!==(p.workspace_id||'');
        if(secret.value.trim()||workspaceChanged||persist.checked!==!!p.saved){
          const payload={key:secret.value.trim(),persist:persist.checked};
          if(!payload.key)payload.use_current=true;
          if(p.id==='anthropic')payload.workspace_id=workspace.value.trim();
          secret.value='';
          const result=await api('providers/'+p.id+'/key',payload);
          Object.assign(p,result,{key_error:null,workspace_id:payload.workspace_id||''});
          for(const id of ['provider','fallback-provider','editor-provider']){
            const option=[...($(id)?.options||[])].find(o=>o.value===p.id);
            if(option)option.textContent=p.name;
          }
          secret.placeholder='Оставить текущий ключ';describe();render();
        }
        const result=await api('providers/'+p.id+'/models');
        catalogs.set(p.id,result.catalog||[]);
        options.replaceChildren(...result.models.map(id=>selectOption(id,id)));
        if(result.models.length===1&&!model.value)model.value=result.models[0];
        status.textContent='Каталог доступен · моделей '+result.models.length;
        badge.textContent='Каталог доступен';
      }catch(err){
        status.textContent=err.message;badge.textContent='Проверьте API';state.className='coord-dot warn';
      }finally{load.disabled=false;update();}
    };
    return item;
  }
  function card(machine){
    const info=machine.info;
    const item=node('article',undefined,'coord-node');
    const heading=node('div',undefined,'coord-node-title');
    const state=machine.loading?'pending':machine.error?'warn':'ok';
    heading.append(node('i',undefined,'coord-dot '+state),node('b',machine.name),node('small',machine.worker?'Узел':'Здесь'));
    item.append(heading,node('small',[os[machine.os]||machine.os,machine.address].filter(Boolean).join(' · '),'muted'));
    if(machine.loading)item.append(node('p','Получаю модели…','muted'));
    else if(machine.error)item.append(node('p',machine.error,'coord-invalid'));
    else if(!info?.catalog_available)item.append(node('p','Узел доступен. Для локальных моделей запустите allpaka serve.','muted'));
    else if(!info.models.length)item.append(node('p','Нет запущенных моделей','muted'));
    else for(const id of info.models){
      const button=node('button',undefined,'coord-pick');
      button.type='button';button.title='Назначить модель агенту';
      button.append(node('span',id),node('span','＋'));button.onclick=()=>choose(machine,id);
      item.append(button);
    }
    if(machine.joined){
      item.append(node('p','По приглашению · только модели','muted'));
      const disconnect=node('button','Отключить','coord-drop');
      disconnect.type='button';
      disconnect.onclick=()=>decision({worker:machine.worker,disconnect:true}).catch(onError);
      item.append(disconnect);
    }
    return item;
  }
  function render(){
    $('coord-nodes').replaceChildren(...[...machines.values()].map(card));
    for(const row of swarmPanel().children)rows.get(row)?.refresh();
    updateSwarmCost();
  }
  async function probeMachine(m,signal){
    try{
      m.info=await api('swarm/probe',{worker:m.worker,provider:'local'},signal);
      delete m.error;
    }catch(err){
      delete m.info;
      m.error=err.message;
    }finally{
      m.loading=false;
      if(!signal?.aborted&&machines.get(m.worker)===m)render();
    }
  }
  function nearby(items){
    const block=$('coord-nearby');block.replaceChildren();
    if(!items.length)return;
    block.append(node('h4','Замечены в сети'),node('p','На этих компьютерах связь с Allpaka пока не подтверждена.','muted'));
    for(const item of items){
      const line=node('div',undefined,'coord-neighbor');
      line.append(node('b',item.name),node('small',item.address));block.append(line);
    }
  }
  function onError(err){$('coord-status').textContent=err.message;}
  async function notifyAgents(){
    const groups=new Map();
    for(const m of collectSwarm().members){
      if(!m.worker||!machines.get(m.worker)?.desktop)continue;
      if(!groups.has(m.worker))groups.set(m.worker,{model:m.model,labels:[]});
      groups.get(m.worker).labels.push(m.label);
    }
    await Promise.all([...groups].map(async([worker,agents])=>{
      try{await api('swarm/client/agents',{worker,agents});}
      catch{notify('Не удалось показать агентов на '+location(worker)+'. Проверьте подключение и модель.');}
    }));
  }
  function inviteVisible(show){
    $('coord-invitation').hidden=!show;
    $('coord-invite').hidden=show;
    if(!show)$('coord-join-command').textContent='';
  }
  async function decision(body){
    await api('swarm/connections',body);
    await refresh();
  }
  function renderPending(links){
    const block=$('coord-pending');
    if(!links.inviting)inviteVisible(false);
    block.replaceChildren();
    for(const candidate of links.pending){
      const row=node('section',undefined,'coord-node');
      row.append(node('b',candidate.name+' · '+candidate.address),
        node('p',candidate.accepting?'Ожидаю подтверждения на втором компьютере…':'Сверьте код на обоих компьютерах.'),
        node('div',candidate.code,'coord-confirmation'));
      const accept=node('button','Код совпадает'),deny=node('button','Отклонить');
      accept.disabled=!!candidate.accepting;
      accept.onclick=()=>decision({worker:candidate.worker,code:candidate.code}).catch(onError);
      deny.onclick=()=>decision({worker:candidate.worker,disconnect:true}).catch(onError);
      const actions=node('div',undefined,'swarm-actions');actions.append(accept,deny);
      row.append(actions);block.append(row);
    }
  }
  // Watch the local registry while a remote team is selected. No repeated
  // LAN scan or model requests: only probe freshly connected clients.
  async function watchConnections(){
    if(document.hidden||watching||discovery)return;
    if(!$('coordinator').open&&($('mode').value!=='swarm'||!collectSwarm().members.some(m=>m.worker_name||joinedRoute(m.worker))))return;
    watching=true;
    try{
      const links=await api('swarm/connections');
      if(discovery)return;
      if($('coordinator').open)renderPending(links);
      const next=new Set(links.workers.map(w=>w.worker));
      let removed=false;
      for(const [id,m] of machines){
        if(m.joined&&!next.has(id)){machines.delete(id);removed=true;}
      }
      const added=links.workers.filter(w=>!machines.has(w.worker)).map(w=>({...w,loading:true}));
      if(!removed&&!added.length)return;
      for(const m of added)machines.set(m.worker,m);
      render();
      const count=[...machines.values()].filter(m=>m.worker).length;
      $('coord-status').textContent=count?'Удалённых узлов — '+count:'Удалённые узлы пока не найдены.';
      await Promise.all(added.map(m=>probeMachine(m)));
      if(!discovery&&!$('coordinator').open&&$('mode').value==='swarm'&&!unavailable(collectSwarm()))await notifyAgents();
    }catch(err){onError(err);}
    finally{watching=false;}
  }
  async function invite(){
    $('coord-invite').disabled=true;
    try{
      const result=await api('swarm/invite',{});
      $('coord-join-command').textContent=result.invitation;
      $('coord-copy').textContent='Копировать';
      inviteVisible(true);await watchConnections();
    }catch(err){onError(err);}
    finally{$('coord-invite').disabled=false;}
  }
  async function refresh(){
    discovery?.abort();
    const task=new AbortController();discovery=task;
    const status=$('coord-status');
    status.textContent='Ищу узлы в локальной сети…';
    $('coord-refresh').disabled=true;
    try{
      const [data,links]=await Promise.all([api('swarm/discover',{},task.signal),api('swarm/connections',undefined,task.signal)]);
      if(task.signal.aborted)return;
      renderPending(links);
      data.workers.push(...links.workers);
      machines.clear();
      for(const m of [{...data.local,worker:''},...data.workers])machines.set(m.worker,{...m,loading:true});
      nearby(data.nearby);render();
      status.textContent=data.error||(data.workers.length?'Удалённых узлов — '+data.workers.length:!data.configured?'Пригласите компьютер или настройте общий ключ для автопоиска.':'Удалённые узлы пока не найдены.');
      await Promise.all([...machines.values()].map(m=>probeMachine(m,task.signal)));
    }catch(err){if(!task.signal.aborted)status.textContent=err.message;}
    finally{
      if(discovery===task){
        discovery=null;
        $('coord-refresh').disabled=false;
        clearTimeout(refreshTimer);
        if($('coordinator').open)refreshTimer=setTimeout(refresh,30000);
      }
    }
  }
  function transcript(message,key,state){
    const posts=message.swarm_dialogue;
    const box=node('details',undefined,'swarm-dialogue');
    box.dataset.openKey=key;box.open=state.get(key)??true;
    const done=posts.filter(p=>p.status==='done').length;
    box.append(node('summary',`Переписка агентов · ${done}/${posts.length}`));
    if(message.dialogue_superseded)box.append(node('p','Переписка до повтора участника. Новый итог составлен по обновлённым отчётам.','muted'));
    for(const post of posts){
      const line=node('div',undefined,'coord-post');
      const head=node('div',undefined,'swarm-report-head');
      const author=message.swarm.find(m=>m.label===post.from);
      head.append(node('b',post.from+' → '+(post.to||'Итог')),node('small',kind[post.kind]+' · раунд '+post.round));
      if(author)head.append(node('small',author.model+' · '+location(author.worker,author.provider,author.worker_name)));
      if(post.status!=='done'){const phase=swarmState(post);head.append(node('span',phase.label,phase.className));}
      line.append(head);
      if(post.content)line.append(node('p',post.content));
      if(post.error)line.append(node('p',post.error,'coord-invalid'));
      box.append(line);
    }
    return box;
  }
  function init(){
    const dialog=$('coordinator');
    setInterval(watchConnections,1500);
    document.addEventListener('visibilitychange',watchConnections);
    let original=null;
    $('coordinator-open').onclick=$('swarm-config').onclick=()=>{
      if(!swarmPanel().children.length)applySwarm(null);
      original=collectSwarm();
      StudioTeams.begin();
      $('coord-cloud').replaceChildren(...providerList().filter(p=>['openai','anthropic'].includes(p.id)).map(cloudCard));
      updateSwarmCost();dialog.showModal();refresh();
    };
    $('coord-close').onclick=()=>dialog.close();
    $('coord-single').onclick=()=>{
      $('team-quick').value='';$('team-quick').onchange();dialog.close();$('prompt').focus();
    };
    $('coord-join').onclick=()=>{dialog.close();$('client-open').click();};
    $('coord-refresh').onclick=refresh;
    $('coord-invite').onclick=invite;
    $('coord-cancel').onclick=()=>decision({worker:'',disconnect:true}).catch(onError);
    $('coord-copy').onclick=async()=>{
      try{await navigator.clipboard.writeText($('coord-join-command').textContent);$('coord-copy').textContent='Скопировано';}
      catch{$('coord-copy').textContent='Выделите команду выше';}
    };
    dialog.addEventListener('close',()=>{
      if(original&&missingRoute()){applySwarm(original);savePrefs();}
      original=null;
      for(const key of $('coord-cloud').querySelectorAll('input[type=password]'))key.value='';
      $('coord-cloud').replaceChildren();
      clearTimeout(refreshTimer);
      if($('mode').value!=='swarm'){discovery?.abort();discovery=null;}
    });
    $('coord-apply').onclick=()=>{
      $('mode').value='swarm';modeHelp();savePrefs();refreshContextModel();
      notifyAgents();
      dialog.close();$('prompt').focus();
    };
  }
  return {member,location,update,synthesis,transcript,init,persistable,unavailable,refresh,choose,notifyAgents};
})();
