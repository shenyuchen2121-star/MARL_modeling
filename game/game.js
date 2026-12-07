/* The player meets anonymous partners at the illustrated counter, one ten-round encounter at a time. */
"use strict";
const $ = id => document.getElementById(id);
const filmMode = document.documentElement.classList.contains("film");
const reduced = matchMedia("(prefers-reduced-motion: reduce)");
const format = String;
const trusteeNames = ["Maya", "Nora", "Elise", "Tessa"];
const investorNames = ["Theo", "Ben"];
const styles = ["cooperative", "individualistic"];
const reputations = ["positive", "negative"];
const anecdotes = {
  positive: [
    name => name + " returned a wallet they found at the bus stop, with every note still inside.",
    name => name + " spent last Saturday delivering groceries for the neighborhood food bank."
  ],
  negative: [
    name => name + " once copied another student's answers during a school exam.",
    name => name + " once noticed a shopkeeper had given them too much change and kept it."
  ]
};
const state = {history: []};
let session = null, partner = null;
let handoff = null, drag = null, replay = null, partnerTimer = null, pauseAt = null;
let seat = new URLSearchParams(location.search).get("seat") === "trustee" ? "trustee" : "investor";
let seatChosen = filmMode, generation = 0, entryValid = true;

function shuffled(items) {
  const copy = items.slice();
  for (let i = copy.length - 1; i > 0; i--) {
    const j = Math.floor(Math.random() * (i + 1));
    [copy[i], copy[j]] = [copy[j], copy[i]];
  }
  return copy;
}

// Names, appearances and order are assigned independently of the model condition.
function makePartners(role) {
  const names = role === "investor" ? trusteeNames : investorNames;
  const identities = shuffled(names.map((name, look) => ({name, look})));
  let conditions;
  if (role === "investor") {
    const cues = {positive: shuffled(anecdotes.positive), negative: shuffled(anecdotes.negative)};
    conditions = shuffled(styles.flatMap(style => reputations.map(reputation => ({style, reputation}))));
    return conditions.map((params, i) => ({
      ...identities[i], params,
      cue: cues[params.reputation].pop()(identities[i].name)
    }));
  }
  const style = shuffled(styles)[0], reputation = shuffled(reputations)[0];
  return shuffled(["ASD", "HC"]).map((group, i) => ({
    ...identities[i], params: {style, reputation, group},
    cue: identities[i].name + " will choose how many tokens to send. You decide how many to return."
  }));
}
function configure(person = null) {
  handoff = null; cancelPartner(); pauseAt = null; generation++; entryValid = true;
  partner = person;
  Object.assign(state, {
    mode: seat === "investor" ? "modelT" : "modelI", phase: "invest", i: 0, r: 0, history: [],
    model: person ? window.TrustModel.create(person.params) : null, partnerExpression: "neutral"
  });
  $("amountInput").value = "0";
}
function investing(){ return state.phase === "invest"; }
function settled(){ return state.phase === "settled"; }
function isModel(){ return investing() ? state.mode === "modelI" : state.mode === "modelT"; }
function offer(){ return investing() ? state.i : state.r; }
function cap(){ return investing() ? 10 : 4 * state.i; }
function dialogOpen(){ return !!document.querySelector("dialog[open]"); }
function cancelPartner(){ if(partnerTimer !== null) clearTimeout(partnerTimer); partnerTimer = null; }
function queuePartner(){
  if(filmMode || !partner || settled() || !isModel() || handoff || dialogOpen() || partnerTimer !== null) return;
  const current = generation;
  partnerTimer = setTimeout(() => {
    partnerTimer = null;
    if(current === generation && !dialogOpen() && isModel() && !settled()) startHandoff();
  }, reduced.matches ? 350 : 850);
}
function pickAmount(amount) {
  state[investing() ? "i" : "r"] = amount;
  entryValid = true;
  $("amountInput").value = String(amount);
}
function adjust(delta) {
  if (handoff || settled() || isModel() || dialogOpen()) return;
  pickAmount(Math.max(0, Math.min(cap(), offer() + delta))); render();
}
function readAmount() {
  if (handoff || settled() || isModel() || dialogOpen()) return;
  const input = $("amountInput"), n = input.valueAsNumber;
  entryValid = input.validity.valid && Number.isInteger(n) && n >= 0 && n <= cap();
  if (entryValid) state[investing() ? "i" : "r"] = n;
  render();
}
function focusAmount() {
  if (!filmMode && !settled() && !isModel() && !dialogOpen()) {
    const input = $("amountInput"); input.focus({preventScroll:true}); input.select();
  }
}

// Both payoff totals and the next model state use the same observed integer exchange.
function settle() {
  const {i, r} = state;
  if (state.model) state.model.observe(i, r);
  const row = {name: partner?.name || "Partner", round: state.history.length+1,
    i, r, investor: 10-i+r, trustee: 4*i-r};
  state.history.push(row);
  if (session) session.rows.push(row);
  state.phase = "settled";
}
function acceptHandoff(){
  if(investing()) {
    if (partner && seat === "investor") {
      state.partnerExpression = state.i < 3 ? "angry" : state.i > 5 ? "smile" : "neutral";
    }
    if(state.i === 0) { state.r = 0; settle(); }
    else { state.phase = "return"; pickAmount(0); }
  } else settle();
}
function next(){
  if(!settled() || handoff || dialogOpen()) return;
  if(state.history.length === 10) {
    if (session.index+1 < session.partners.length) {
      session.index++; introducePartner();
    } else showEnd();
    return;
  }
  if (seat === "trustee") {
    const {i, r} = state.history.at(-1);
    state.partnerExpression = r < i ? "angry" : r > 1.5 * i ? "happy" : "neutral";
  }
  state.phase = "invest"; state.i = 0; state.r = 0;
  pickAmount(0); render(); focusAmount(); queuePartner();
}
function startHandoff(){
  if(handoff || settled() || filmMode || !partner || dialogOpen()) return;
  if(isModel()) {
    if(investing()) state.i = state.model.sampleInvestment();
    else state.r = state.model.sampleRepayment(state.i);
  } else if (!entryValid) return;
  handoff = {phase:investing() ? "investment" : "repayment", amount:offer(),
    start:performance.now(), duration:reduced.matches ? 0 : 1250};
  if(handoff.duration === 0) completeHandoff(); else render();
}
function completeHandoff(){
  handoff = null; acceptHandoff(); render();
  if (settled() && state.history.length === 10 && session.index+1 === session.partners.length) {
    showEnd(); return;
  }
  if(settled()) $("nextButton").focus({preventScroll:true}); else focusAmount();
  queuePartner();
}

// Present the current offer and an anonymous, session-wide history, with totals for this partner.
function render(){
  const isI=investing(), done=settled(), moving=!!(handoff||replay?.moving), n=offer(), auto=isModel();
  const last=state.history.at(-1), round=state.history.length+(done?0:1), finished=done&&round===10;
  const name=partner?.name || "Your partner";
  $("partnerHeading").textContent = partner ? "At the counter with " + name : "The Trust Game";
  $("partnerProgress").textContent = session ? "Partner " + (session.index+1) + " of " + session.partners.length : "";
  $("roundNum").textContent = String(round).padStart(2,"0");
  $("timeline").innerHTML=Array.from({length:10},(_,k)=>'<i class="'+(k<state.history.length?'complete':k+1===round?'active':'')+'"></i>').join("");
  $("statusText").textContent = finished ? "Ten rounds complete" : done ? "Round complete" :
    moving ? "Handing over…" : auto ? name + " is choosing" : "Your turn";
  $("invWho").textContent=seat==="investor"?"You":name;
  $("truWho").textContent=seat==="trustee"?"You":name;
  $("exchangeStage").dataset.seat=seat;
  $("exchangeStage").dataset.phase=done?"settled":isI?"investment":"repayment";
  $("exchangeStage").classList.toggle("passing",moving);
  const picking=!auto&&!done&&!moving&&seatChosen;
  $("purseHit").hidden=!picking; $("purseHit").disabled=!picking||n>=cap();
  $("handHit").hidden=!picking; $("handHit").disabled=!picking||!entryValid;
  $("handTag").textContent="Give "+n;
  $("purseTag").textContent="Pick +1";
  $("handHit").setAttribute("aria-label","Give "+n+" tokens to your partner");
  $("offerPile").hidden=!picking||n<=0; $("pileNumber").textContent=n;
  $("offerPile").setAttribute("aria-label",n+" tokens offered. Put one back or hand over the offer.");
  $("walletKicker").textContent=done?"":isI?"Investment":"Repayment";
  $("offerValue").textContent=done?"Round "+round+" complete":auto&&!moving&&!filmMode?"Partner’s turn":n+" / "+cap()+" tokens";
  $("walletActions").hidden=!picking || filmMode;
  $("amountInput").max=String(cap());
  $("amountInput").setAttribute("aria-invalid",String(picking && !entryValid));
  $("amountHint").hidden=!picking||entryValid;
  $("amountHint").textContent=entryValid?"":"Enter a whole number from 0 to "+cap()+".";
  $("giveButton").disabled=!picking||!entryValid;
  $("giveButton").textContent="Give "+n+" →";
  $("nextButton").hidden=!done; $("nextButton").style.display=done?"inline-block":"none";
  $("nextButton").textContent=finished?(session && session.index+1<session.partners.length?"Meet next partner →":"View results →"):"Next round →";
  $("feedbackLabel").textContent=done?"This round":isI&&last?"Last round":"At the counter";
  function summary(row,prefix) {
    return seat==="investor" ? prefix+"you sent "+row.i+" and your partner returned "+row.r+"." :
      prefix+"your partner sent "+row.i+" and you returned "+row.r+".";
  }
  if(done){
    $("feedbackTitle").textContent=summary(last,"This round ");
    const own=last[seat==="investor"?"investor":"trustee"], other=last[seat==="investor"?"trustee":"investor"];
    $("feedbackSub").textContent="You kept "+own+" tokens. Your partner kept "+other+".";
  }else if(isI&&last){
    $("feedbackTitle").textContent=summary(last,"Last round ");
    $("feedbackSub").textContent="";
  }else if(isI){
    $("feedbackTitle").textContent=seat==="investor"?"You start with 10 tokens.":"Your partner starts with 10 tokens.";
    $("feedbackSub").textContent="Each token sent becomes four.";
  }else{
    $("feedbackTitle").textContent=seat==="trustee"?"Your partner sent "+state.i+" tokens.":"You sent "+state.i+" tokens.";
    $("feedbackSub").textContent=(seat==="trustee"?"You received ":"Your partner received ")+(4*state.i)+" tokens.";
  }
  const yours=seat==="investor"?"investor":"trustee", theirs=seat==="investor"?"trustee":"investor";
  $("totalI").textContent=state.history.reduce((a,x)=>a+x[yours],0);
  $("totalR").textContent=state.history.reduce((a,x)=>a+x[theirs],0);
  $("partnerPayoffLabel").textContent=partner ? name+"’s payoff total" : "Partner payoff total";
  const rows=session?.rows || state.history;
  $("exportButton").disabled=!rows.length;
  $("history").innerHTML=rows.length?rows.map(row=>"<tr>"+[row.name,row.round,row.i,4*row.i,row.r,row.investor,row.trustee].map(cell=>"<td>"+cell+"</td>").join("")+"</tr>").join(""):'<tr><td class="empty" colspan="7">Play a round to see your exchanges here.</td></tr>';
  drawScene(performance.now());
}

function openSetup(){
  cancelPartner(); clearDrag(); pauseAt=performance.now();
  $("cancelSetup").hidden=!seatChosen;
  $("startNote").textContent=seatChosen?"Choosing a role starts a new session.":"";
  $("setupDlg").showModal();
}
function chooseSeat(selected){
  seat=selected; seatChosen=true; clearDrag();
  session={partners:makePartners(seat),index:0,rows:[],guess:null};
  $("setupDlg").close(); introducePartner();
}
function introducePartner(){
  configure(session.partners[session.index]); render();
  $("partnerIndex").textContent="Partner "+(session.index+1)+" of "+session.partners.length;
  $("partnerTitle").textContent="Meet "+partner.name;
  $("partnerCue").textContent=partner.cue;
  $("partnerDlg").showModal();
}
function beginPartner(){
  $("partnerDlg").close(); focusAmount(); queuePartner();
}
function resumeGame(){
  if(!seatChosen) return;
  if(handoff && pauseAt!==null) handoff.start+=performance.now()-pauseAt;
  pauseAt=null; if($("setupDlg").open) $("setupDlg").close(); queuePartner();
}
function showEnd() {
  const quiz = seat==="trustee", unanswered = quiz && session.guess===null;
  $("guessChoices").hidden=!unanswered;
  $("finishGuess").hidden=unanswered;
  $("guessFeedback").textContent="";
  if (quiz) {
    $("guessTitle").textContent="Which partner do you think has ASD, and which is the healthy control (HC)?";
    $("guessPrompt").textContent="Choose the pairing you think is correct.";
    const [first, second] = session.partners;
    $("guessFirst").textContent = `${first.name} (ASD) · ${second.name} (HC)`;
    $("guessSecond").textContent = `${second.name} (ASD) · ${first.name} (HC)`;
    if(!unanswered) showAnswer();
  } else {
    $("guessTitle").textContent="Four partners, forty rounds";
    const total=session.rows.reduce((sum,row)=>sum+row.investor,0);
    $("guessPrompt").textContent="Your payoff across all four partners was "+total+" tokens.";
  }
  $("guessDlg").showModal();
}
function chooseGroup(index){
  if (!session || seat!=="trustee" || session.guess!==null || session.rows.length!==20) return;
  session.guess=index; showAnswer(); $("finishGuess").focus();
}
function showAnswer() {
  const [asd,hc]=["ASD","HC"].map(group=>session.partners.find(p=>p.params.group===group));
  const correct=session.partners[session.guess]===asd;
  $("guessChoices").hidden=true; $("finishGuess").hidden=false;
  $("guessTitle").textContent=correct?"You're right!":"That's incorrect.";
  $("guessPrompt").textContent=asd.name+" has ASD. "+hc.name+" is the healthy control (HC).";
}
function downloadCSV(){
  const rows=session?.rows||[];
  if(!rows.length) return;
  const h="partner,round,investment,amount_available,repayment,investor_payoff,trustee_payoff";
  const lines=rows.map(v=>[v.name,v.round,v.i,4*v.i,v.r,v.investor,v.trustee].join(","));
  const url=URL.createObjectURL(new Blob(["\uFEFF"+[h,...lines].join("\r\n")],{type:"text/csv;charset=utf-8"}));
  const a=document.createElement("a"); a.href=url; a.download="trust-game.csv"; a.click();
  setTimeout(()=>URL.revokeObjectURL(url),1500);
}

// Place transparent interactive targets on the artist's purse and waiting palm.
function drawScene(now){
  const c=$("exchangeCanvas"),actors=window.MarketCharacters;
  if(!actors)return;
  let phase=settled()?"idle":investing()?"investment":"repayment",progress=0,n=offer(),clock=now/1000;
  if(replay){phase=replay.phase;progress=replay.progress;n=replay.amount;clock=replay.clock;}
  else if(handoff){phase=handoff.phase;n=handoff.amount;progress=Math.min(1,(now-handoff.start)/handoff.duration);}
  const portrait = partner ? {partnerLook: partner.look, partnerExpression: state.partnerExpression} : {};
  actors.draw(c,{view:seat,...portrait,phase,progress,amount:n,clock,reducedMotion:!filmMode&&reduced.matches});
  const a=actors.anchors(phase,progress,n,seat);
  function position(id,pt){
    const xy=actors.toScreen(c,pt),el=$(id);
    el.style.left=xy.x+"px";el.style.top=xy.y+"px";
  }
  position("purseHit",a.ownPurse);position("handHit",a.partnerPalm);
  position("offerPile",{x:a.ownPurse.x+(0.5-a.ownPurse.x)*.83,y:a.ownPurse.y-.012});
}
function tick(now){
  if(pauseAt!==null){requestAnimationFrame(tick);return;}
  if(handoff&&now>=handoff.start+handoff.duration)completeHandoff();
  else if(!document.hidden&&(!reduced.matches||handoff))drawScene(now);
  if(!filmMode)requestAnimationFrame(tick);
}
new ResizeObserver(()=>drawScene(performance.now())).observe($("exchangeStage"));
function clearDrag(){
  if(!drag)return;
  const d=drag;drag=null;
  $("movingStack").hidden=true;$("exchangeStage").classList.remove("dragging","over-hand");
  if(d.el.hasPointerCapture(d.id))d.el.releasePointerCapture(d.id);
}
function near(el,x,y,margin=10){
  const b=el.getBoundingClientRect();return x>=b.left-margin&&x<=b.right+margin&&y>=b.top-margin&&y<=b.bottom+margin;
}
let suppressClick=false;
function movable(id){
  const el=$(id);
  el.addEventListener("pointerdown",e=>{
    if(e.button!==0||drag||handoff||settled()||isModel())return;
    drag={id:e.pointerId,el,startX:e.clientX,startY:e.clientY,started:false};
    el.setPointerCapture(e.pointerId);
  });
  el.addEventListener("pointermove",e=>{
    if(!drag||drag.id!==e.pointerId)return;
    if(!drag.started&&Math.hypot(e.clientX-drag.startX,e.clientY-drag.startY)<6)return;
    drag.started=true;
    $("exchangeStage").classList.add("dragging");
    $("exchangeStage").classList.toggle("over-hand",near($("handHit"),e.clientX,e.clientY,13));
    const b=$("exchangeStage").getBoundingClientRect(),stack=$("movingStack");
    stack.hidden=false;stack.textContent=el.id==="purseHit"?"1":format(offer());
    stack.style.left=(e.clientX-b.left)+"px";stack.style.top=(e.clientY-b.top)+"px";
  });
  el.addEventListener("pointerup",e=>{
    if(!drag||drag.id!==e.pointerId)return;
    const moved=drag.started, toHand=near($("handHit"),e.clientX,e.clientY,13),toPurse=near($("purseHit"),e.clientX,e.clientY,6),onCounter=near($("exchangeStage"),e.clientX,e.clientY,0);
    clearDrag();
    if(!moved)return;
    suppressClick=true;setTimeout(()=>{suppressClick=false;},0);
    if(toHand){if(id==="purseHit")adjust(1);startHandoff();}
    else if(id==="offerPile"&&toPurse)adjust(-offer());
    else if(id==="purseHit"&&onCounter&&!toPurse)adjust(1);
  });
  el.addEventListener("pointercancel",clearDrag);
  el.addEventListener("lostpointercapture",clearDrag);
  el.addEventListener("click",()=>{if(!suppressClick)adjust(id==="purseHit"?1:-1);});
}
movable("purseHit");movable("offerPile");
$("handHit").onclick=startHandoff; $("giveButton").onclick=startHandoff;
$("amountInput").oninput=readAmount;
$("amountInput").onkeydown=e=>{if(e.key==="Enter"){e.preventDefault();startHandoff();}};
$("nextButton").onclick=next; $("exportButton").onclick=downloadCSV;
$("rulesButton").onclick=()=>{cancelPartner();clearDrag();pauseAt=performance.now();$("ruleDlg").showModal();};
$("ruleDlg").addEventListener("close",resumeGame);
$("settingsButton").onclick=openSetup; $("cancelSetup").onclick=resumeGame;
$("chooseInvestor").onclick=()=>chooseSeat("investor"); $("chooseTrustee").onclick=()=>chooseSeat("trustee");
$("setupDlg").addEventListener("cancel",e=>{e.preventDefault();resumeGame();});
$("beginPartner").onclick=beginPartner;
$("partnerDlg").addEventListener("cancel",e=>e.preventDefault());
$("guessFirst").onclick=()=>chooseGroup(0); $("guessSecond").onclick=()=>chooseGroup(1);
$("guessDlg").addEventListener("cancel",e=>{if(seat==="trustee"&&session.guess===null)e.preventDefault();});
$("finishGuess").onclick=()=>{$("guessDlg").close();$("records").scrollIntoView({block:"start"});};
document.querySelectorAll("nav a").forEach(a=>a.onclick=()=>document.querySelectorAll("nav a").forEach(x=>x.classList.toggle("active",x===a)));

// Replay the same ledger and character paths from an explicit film clock.
window.trustFilm=Object.freeze({seek(t,view){
  if(!filmMode)return;
  if(view==="investor"||view==="trustee")seat=view;
  configure();replay=null;
  if(t<16)state.i=Math.max(0,Math.min(6,Math.round((t-10)*1.3)));
  else{
    state.i=6;
    if(t>=19){
      acceptHandoff();
      state.r=t<22?0:Math.max(0,Math.min(8,Math.round((t-22)*2.3)));
      if(t>=30){state.r=8;acceptHandoff();}
      if(t>=32){state.phase="invest";state.i=0;state.r=0;}
    }
  }
  const forward=t>=16&&t<19,back=t>=27&&t<30;
  replay={phase:forward?"investment":back?"repayment":settled()?"idle":investing()?"investment":"repayment",moving:forward||back,
    progress:forward?(t-16)/3:back?(t-27)/3:0,amount:forward?6:back?8:offer(),clock:t};
  render();
}});
configure();render();
if(filmMode){
  window.trustFilm.seek(8);
  if(parent!==window){
    window.addEventListener("message",e=>{
      if(e.source!==parent||e.data?.type!=="market-film-seek"||!Number.isFinite(e.data.time))return;
      window.trustFilm.seek(e.data.time);
      const height=Math.ceil(Math.max($("walletBar").getBoundingClientRect().bottom,$("feedback").getBoundingClientRect().bottom));
      parent.postMessage({type:"market-film-frame",id:e.data.id,height},"*");
    });
    parent.postMessage({type:"market-film-ready"},"*");
  }
}else{openSetup();requestAnimationFrame(tick);}
