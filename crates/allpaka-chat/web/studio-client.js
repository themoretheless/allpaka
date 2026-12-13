/* The local, inference-only side of a Studio connection. Invitations and
 * confirmation codes live in the open dialog only. No provider key enters it. */
const StudioClient=(()=>{
  const phases={connecting:'Подключение…',verify:'Сверьте код',waiting:'Ждём подтверждения координатора',ready:'Подключено',failed:'Ошибка подключения',closed:'Координатор отключился'};
  const stages={report:'Отчёт',question:'Вопрос',answer:'Ответ',revision:'Вывод',synthesis:'Итог',critic:'Проверка'};
  const labels={running:'В работе',done:'Готово',error:'Не удалось получить ответ',truncated:'Ответ неполный',cancelled:'Остановлено'};
  let timer=null,revision=0,modelsVersion=0,lookup=0,code='',busy=false,lastJobs='',defaults=null;
  let profile=null,profileLoaded=false,saving=false;
  function problem(err){
    const box=$('client-error');box.hidden=!err;box.textContent=err?.message||err||'';
  }
  function port(){
    const value=$('client-port').valueAsNumber;
    if(!Number.isInteger(value)||value<1||value>65535)throw new Error('Укажите порт от 1 до 65535');
    return value;
  }
  function canConnect(){
    $('client-connect').disabled=busy||!$('client-model').value||!$('client-url').value.trim();
    const same=profile&&profile.model===$('client-model').value&&profile.port===$('client-port').valueAsNumber;
    $('client-save').disabled=saving||!$('client-model').value||!!same;
    $('client-forget').hidden=!profile;
    $('client-forget').disabled=saving;
    $('client-saved').textContent=!profile?'':same?'Сохранено':'Сохранено · '+profile.model+' · '+profile.port;
  }
  async function saveProfile(clear){
    if(saving)return;
    saving=true;problem(null);canConnect();
    try{
      const value=clear?null:{port:port(),model:$('client-model').value};
      const result=await api('swarm/client',{action:'save_profile',profile:value});
      profile=result.profile;profileLoaded=true;
    }catch(e){problem(e);}
    finally{saving=false;canConnect();}
  }
  async function models(preferred){
    const check=++modelsVersion;
    const choices=$('client-model'),before=preferred||choices.value;
    choices.replaceChildren();canConnect();
    const status=$('client-model-state');status.textContent='Получаю список моделей…';
    try{
      const result=await api('swarm/client',{action:'models',port:port()});
      if(check!==modelsVersion)return;
      choices.replaceChildren(...result.models.map(id=>{const opt=node('option',id);opt.value=id;return opt;}));
      const desired=before||(profile?.port===port()?profile.model:'');
      if(desired)choices.value=desired;
      status.textContent=!result.models.length?'Запустите локальную модель и обновите список.':
        desired&&!choices.value?'Модель «'+desired+'» недоступна. Выберите запущенную модель.':'Доступно моделей — '+result.models.length;
      if(!result.models.length)desktop.suggest();
    }catch(e){if(check===modelsVersion){status.textContent=e.message;desktop.suggest();}}
    finally{canConnect();}
  }
  async function search(){
    const seq=++lookup,area=$('client-offers');area.replaceChildren(node('p','Ищу приглашения…','muted'));
    $('client-search').disabled=true;
    try{
      const found=await api('swarm/invitations',{});
      if(seq!==lookup||!$('studio-client').open)return;
      area.replaceChildren();
      if(!found.length)area.append(node('p','На другом компьютере откройте «Координатор» и нажмите «Пригласить компьютер».','muted'));
      for(const item of found){
        const row=node('button',undefined,'client-offer');row.type='button';
        row.append(node('b',item.name),node('span',item.address));
        row.onclick=()=>{
          for(const option of area.children)option.setAttribute('aria-pressed',String(option===row));
          $('client-url').value=item.invitation;canConnect();
        };
        area.append(row);
      }
    }catch(e){if(seq===lookup)area.replaceChildren(node('p',e.message,'coord-invalid'));}
    finally{if(seq===lookup)$('client-search').disabled=false;}
  }
  function agents(c){
    const box=$('client-agents');
    const labels=[...new Set([...(c?.agents||[]),...(c?.jobs||[]).filter(job=>job.status==='running').map(job=>job.agent)])];
    box.replaceChildren();
    if(!labels.length)return;
    box.append(node('h3','Агенты на этом компьютере'));
    for(const name of labels){
      const row=node('div',undefined,'client-agent');
      const running=c.jobs.some(j=>j.agent===name&&j.status==='running');
      const ready=c.phase==='ready';
      row.append(node('i',undefined,'coord-dot '+(running?'pending':ready?'ok':'')),node('b',name),
        node('small',!ready?'Отключён':running?'В работе':'Назначен'));
      box.append(row);
    }
  }
  function jobs(list){
    const sig=JSON.stringify(list);
    if(sig===lastJobs)return;
    lastJobs=sig;
    const panel=$('client-jobs');
    const state=new Map([...panel.querySelectorAll('details[data-job]')].map(d=>[d.dataset.job,d.open]));
    panel.replaceChildren();
    if(!list.length)panel.append(node('p','Здесь появятся запросы к вашей модели и её ответы.','muted'));
    for(const job of list){
      const item=node('details',undefined,'client-job');
      item.dataset.job=String(job.id);item.open=state.get(item.dataset.job)??(job===list[0]);
      const header=node('summary');
      header.append(node('b',job.agent||'Локальная модель'),node('span',stages[job.stage]||'Запрос'),
        node('small',labels[job.status]||job.status,job.status==='done'?'swarm-ok':job.status==='running'?'swarm-run':'swarm-err'));
      const meta=[job.model];
      if(job.elapsed_ms)meta.push((job.elapsed_ms/1000).toFixed(1)+' с');
      if(job.tokens!=null)meta.push(job.tokens+' ток.');
      item.append(header,node('small',meta.join(' · '),'muted'));
      if(job.prompt){
        const prompt=node('details',undefined,'client-prompt');
        prompt.dataset.job='in-'+job.id;prompt.open=state.get(prompt.dataset.job)??false;
        prompt.append(node('summary','Полученное задание'),node('p',job.prompt));
        item.append(prompt);
      }
      if(job.content)item.append(node('p',job.content));
      panel.append(item);
    }
  }
  function render(data){
    const c=data.connection,alive=c&&!['closed','failed'].includes(c.phase);
    const peer=c?.address||'';
    $('client-state').textContent=c?phases[c.phase]+' · '+peer:'Нет активного подключения';
    $('client-light').className='coord-dot '+(c?.phase==='ready'?'ok':alive?'pending':'');
    $('client-count').textContent=alive?(c.phase==='ready'?' · '+c.calls:' · …'):'';
    $('client-settings').hidden=!!alive;
    $('client-active').hidden=!c;
    $('client-disconnect').hidden=!c;
    $('client-disconnect').textContent=alive?'Отключиться':'Очистить';
    if(c?.error)problem(c.error);
    code=c?.code||'';$('client-code').textContent=code;
    $('client-verify').hidden=!code;
    $('client-accept').disabled=c?.phase!=='verify'||busy;
    $('client-model-name').textContent=c?.model||'';
    $('client-calls').textContent='Запросов · '+(c?.calls||0);
    agents(c);jobs(c?.jobs||[]);
    defaults=data.port;
    $('desktop-models').hidden=!data.desktop_models;
    $('desktop-open').hidden=!data.desktop_models||!!alive;
    if(!$('client-port').value)$('client-port').value=String(defaults||8099);
    if(data.name)$('client-host').textContent=data.name+' · клиент Allpaka Studio';
    clearTimeout(timer);
    if(alive||$('studio-client').open)timer=setTimeout(()=>refresh().catch(problem),alive&&$('studio-client').open?750:4000);
  }
  async function refresh(){
    const seq=++revision;
    const data=await api('swarm/client');
    if(seq!==revision)return;
    render(data);
    return data;
  }
  async function apply(action){
    if(busy)return;
    const seq=++revision;clearTimeout(timer);busy=true;problem(null);canConnect();
    try{
      const body={action};
      if(action==='connect'){
        body.port=port();body.model=$('client-model').value;body.invitation=$('client-url').value.trim();
      }
      if(action==='confirm')body.code=code;
      const result=await api('swarm/client',body);
      if(seq!==revision)return;
      if(action==='connect'){
        $('client-url').value='';$('client-offers').replaceChildren();
      }
      render(result);
      if(action==='disconnect'&&$('studio-client').open){models();search();}
    }catch(e){problem(e);refresh().catch(problem);}
    finally{busy=false;canConnect();$('client-accept').disabled=!code||$('client-verify').hidden||action==='confirm';}
  }
  // Available only when this native window owns its Studio service.
  const desktop=(()=>{
    let seq=0,pending=false,watch=null,managed=null,launched='';
    function status(text,error=false){
      const box=$('desktop-state');box.textContent=text;box.classList.toggle('problem',error);
    }
    function controls(){
      $('desktop-list').disabled=$('desktop-downloads').disabled=pending;
      $('desktop-start').disabled=pending||!$('desktop-file').value||!!managed;
      $('desktop-stop').disabled=pending;
      $('desktop-use').disabled=pending||!managed?.model;
    }
    function suggest(){
      if(!$('desktop-models').hidden&&!$('client-settings').hidden)$('desktop-models').open=true;
    }
    async function request(action){
      if(pending)return;
      const version=++seq;
      pending=true;controls();clearTimeout(watch);
      const body={action};
      if(action==='start'){
        body.key=$('desktop-file').value;
        status('Запускаю локальную модель…');
      }
      if(action==='stop')body.instance=managed.instance;
      if(action==='list')status('Проверяю библиотеку…');
      try{
        const state=await api('desktop/models',body);
        if(version!==seq)return;
        managed=state.managed;
        $('desktop-downloads').hidden=!state.downloads;
        $('desktop-start').textContent='Запустить · '+state.port;
        if(state.models){
          const select=$('desktop-file'),before=select.value;
          select.replaceChildren(...state.models.map(m=>{
            const size=m.bytes>=1073741824?(m.bytes/1073741824).toFixed(1)+' ГиБ':Math.ceil(m.bytes/1048576)+' МиБ';
            const option=node('option',m.name+' · '+size+' · '+m.source);option.value=m.key;return option;
          }));
          if(state.models.some(m=>m.key===before))select.value=before;
        }
        $('desktop-pick').hidden=!!managed||!$('desktop-file').options.length;
        $('desktop-stop').hidden=!managed;
        $('desktop-use').hidden=!managed?.model;
        if(managed){
          if(action==='start')launched=managed.instance;
          if(!managed.model)status('Загрузка · '+managed.name+'…');
          else{
            status('Запущена · '+managed.model+' · порт '+state.port);
            if(launched===managed.instance){
              launched='';$('client-port').value=String(state.port);
              models(managed.model);
              if($('provider').value==='local')refreshModels('local',{selectFirst:true}).catch(problem);
            }
          }
        }else if(action==='stop'){
          status('Модель остановлена.');
          models();
        }else if(state.error)status(state.error,true);
        else if(!state.models&&action==='downloads')status('Менеджер открывается в отдельном окне. После скачивания обновите библиотеку.');
        else if(state.models)status(state.models.length?'Доступно файлов · '+state.models.length:'В библиотеке нет GGUF. Скачайте модель или добавьте её в ~/.allpaka/models.');
      }catch(e){status(e.message,true);}
      finally{
        if(version===seq){
          pending=false;controls();
          if(managed&&$('studio-client').open&&!$('client-settings').hidden){
            watch=setTimeout(()=>request('status'),managed.model?4000:650);
          }
        }
      }
    }
    async function use(){
      if(!managed?.model)return;
      const id=managed.model;
      try{
        const result=await api('providers/local/models');
        if(!result.models.includes(id))throw new Error('Модель уже остановлена. Обновите список.');
        if(!$('studio-client').open||id!==managed?.model)return;
        $('provider').value='local';$('model').value=id;
        $('team-quick').value='';$('team-quick').onchange();
        renderModelInfo();refreshContextModel();savePrefs();
        $('studio-client').close();
        refreshModels('local').catch(fail);
        $('prompt').focus();
      }catch(e){status(e.message,true);}
    }
    function init(){
      $('desktop-open').onclick=()=>{$('model-pop').open=false;open(true).catch(problem);};
      $('desktop-models').ontoggle=()=>{if($('desktop-models').open)request('list');};
      $('desktop-list').onclick=()=>request('list');
      $('desktop-downloads').onclick=()=>request('downloads');
      $('desktop-start').onclick=()=>request('start');
      $('desktop-stop').onclick=()=>request('stop');
      $('desktop-use').onclick=use;
      $('desktop-file').onchange=controls;
    }
    return {init,suggest,refresh(){if($('desktop-models').open)request('list');},
      close(){seq++;clearTimeout(watch);pending=false;controls();}};
  })();
  async function open(library=false){
    $('studio-client').showModal();problem(null);
    const state=await refresh();
    if(!$('studio-client').open)return;
    if(!state?.connection||['failed','closed'].includes(state.connection.phase)){
      search();
      if(!profileLoaded){
        const version=modelsVersion;
        try{
          const result=await api('swarm/client',{action:'profile'});
          if(!$('studio-client').open||version!==modelsVersion)return;
          profile=result.profile;profileLoaded=true;
          if(profile)$('client-port').value=String(profile.port);
        }catch(e){problem(e);}
      }
      models();
      if(state?.desktop_models){
        if(library)desktop.suggest();
        desktop.refresh();
      }
    }
  }
  function init(){
    $('client-host').textContent='Локальная модель · клиент Allpaka Studio';
    $('client-open').onclick=()=>open().catch(problem);
    $('client-close').onclick=()=>$('studio-client').close();
    $('studio-client').addEventListener('close',()=>{
      desktop.close();
      lookup++;modelsVersion++;$('client-search').disabled=false;
      $('client-url').value='';$('client-offers').replaceChildren();
    });
    $('client-connect').onclick=()=>apply('connect');
    $('client-disconnect').onclick=()=>apply('disconnect');
    $('client-accept').onclick=()=>apply('confirm');
    $('client-models').onclick=()=>models();$('client-search').onclick=search;
    $('client-save').onclick=()=>saveProfile(false);
    $('client-forget').onclick=()=>saveProfile(true);
    desktop.init();
    $('client-port').oninput=()=>{modelsVersion++;$('client-model').replaceChildren();canConnect();};
    $('client-port').onchange=()=>models();
    $('client-model').onchange=$('client-url').oninput=canConnect;
    canConnect();
    refresh().catch(problem);
  }
  return {init,open};
})();
