/* Named teams live on the Studio server. A chat always gets its own copy. */
const StudioTeams=(()=>{
  let teams=[],editing=null,busy=false,request=0,ready=false;
  const option=(id,text)=>{const o=node('option',text);o.value=id;return o;};
  const signature=swarm=>{
    const s=StudioCoordinator.persistable(swarm);
    return JSON.stringify([s.members.map(m=>[m.label,m.role,m.provider,m.model,m.worker||'',m.worker_name||'',m.worker_project||'',m.model_only]),
      s.rounds,s.dialogue_rounds,s.critic,s.synthesis_member,s.synthesis_provider,s.synthesis_model,s.max_steps_per_member,s.report_bytes]);
  };
  function sync(){
    if(!ready||!swarmPanel().children.length)return;
    const currentTeam=collectSwarm(),swarm=$('mode').value==='swarm',sig=signature(currentTeam);
    const found=teams.find(t=>signature(t.swarm)===sig);
    $('team-quick').value=swarm?(found?.id||'custom'):'';
    const note=$('team-note'),problem=swarm?StudioCoordinator.unavailable(currentTeam):'';
    const direct=swarm&&!problem?[...new Set(currentTeam.members.filter(m=>m.worker?.endsWith('.joined.allpaka.invalid')).map(m=>m.worker_name||m.label))]:[];
    note.dataset.state=direct.length?'online':'';
    note.textContent=problem||(direct.length?'Прямое подключение · '+direct.join(', '):'');
  }
  function show(text,bad=false){
    $('team-status').textContent=text;
    $('team-status').classList.toggle('coord-invalid',bad);
  }
  function select(team){
    editing=team||null;
    $('team-choice').value=team?.id||'';
    $('team-name').value=team?.name||'';
    $('team-copy').hidden=$('team-remove').hidden=!team;
    $('team-save').textContent=team?'Обновить':'Сохранить';
    show(team?'Доступна во всех чатах. Изменения вступят в силу после обновления.':'В команде сохраняются роли, модели и компьютеры. Ключи и приглашения не сохраняются.');
  }
  function render(){
    const options=()=>teams.map(t=>option(t.id,t.name));
    $('team-quick').replaceChildren(option('','Одна модель'),...options(),option('custom','Своя команда…'),option('edit','Настроить команды…'));
    $('team-choice').replaceChildren(option('','Новая команда'),...options());
    $('team-choice').value=editing?.id||'';
    ready=true;sync();
  }
  async function reload(){
    const id=++request;
    const list=await api('swarm/teams');
    if(id!==request)return;
    teams=list;render();
  }
  async function write(remove=false){
    if(busy)return;
    const original=editing,name=$('team-name').value.trim();
    if(!remove&&!name){show('Введите название команды',true);$('team-name').focus();return;}
    if(remove&&(!original||!confirm('Удалить команду «'+original.name+'»? История чатов сохранится.')))return;
    const key=original?{id:original.id,revision:original.revision}:{};
    busy=true;
    try{
      const saved=remove?await api('swarm/teams/remove',key):await api('swarm/teams',{...key,name,swarm:collectSwarm()});
      request++;
      teams=teams.filter(t=>t.id!==original?.id);
      if(!remove)teams.push(saved);
      render();
      if(editing===original){
        select(remove?null:saved);
        show(remove?'Команда удалена.':'«'+saved.name+'» сохранена. Выбирайте её под полем ввода в любом чате.');
      }
    }catch(e){show(e.message,true);}
    finally{busy=false;}
  }
  function begin(){
    const sig=signature(collectSwarm());
    select(teams.find(t=>signature(t.swarm)===sig));
    reload().catch(e=>show(e.message,true));
  }
  async function openSelection(){
    const fragment=window.location.hash;
    if(fragment==='#client'){
      history.replaceState(null,'',window.location.pathname+window.location.search);
      await StudioClient.open();
      return;
    }
    if(fragment!=='#coordinator'&&!fragment.startsWith('#team/'))return;
    const wanted=fragment.slice('#team/'.length);
    history.replaceState(null,'',window.location.pathname+window.location.search);
    await reload();
    if(fragment.startsWith('#team/')){
      if(!teams.some(t=>t.id===wanted))throw new Error('Сохранённая команда не найдена');
      $('team-quick').value=wanted;$('team-quick').onchange();
    }
    $('coordinator-open').click();
  }
  function init(){
    $('team-save').onclick=()=>write();
    $('team-remove').onclick=()=>write(true);
    $('team-copy').onclick=()=>{
      const name=$('team-name').value;
      select(null);$('team-name').value=(name+' · копия').slice(0,80);
      $('team-name').select();
    };
    $('team-choice').onchange=()=>{
      const selected=teams.find(t=>t.id===$('team-choice').value);
      select(selected);applySwarm(selected?.swarm);
      if(!selected)$('team-name').focus();
    };
    $('team-quick').onchange=()=>{
      const id=$('team-quick').value;
      if(id==='edit'||id==='custom'){$('coordinator-open').click();sync();return;}
      const team=teams.find(t=>t.id===id);
      if(id&&!team)return;
      clearSubmitError();
      if(team)applySwarm(team.swarm);
      $('mode').value=team?'swarm':'chat';modeHelp();savePrefs();refreshContextModel();
      if(team?.swarm.members.some(m=>m.worker||m.worker_name))StudioCoordinator.refresh().then(()=>{
        if($('team-quick').value===id&&!$('coordinator').open)StudioCoordinator.notifyAgents();
      });
      $('prompt').focus();
    };
    reload().catch(e=>show(e.message,true));
    window.addEventListener('focus',()=>{if(!$('coordinator').open)reload().catch(()=>{});});
  }
  return {begin,init,sync,openSelection};
})();
