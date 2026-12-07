/* Saturday Market. Two neighbors, drawn in a 960 by 360 scene, exchange a clutch of tokens.
   The caller owns the clock. A scene at a given progress and time always draws the same way. */
(function () {
  "use strict";

  const W = 960, H = 360, outline = "#302925";
  const clamp = (value, lo = 0, hi = 1) => Math.max(lo, Math.min(hi, value));
  const mix = (a, b, t) => a + (b - a) * t;
  const smooth = t => { t = clamp(t); return t * t * (3 - 2 * t); };
  const ramp = (v, a, b) => smooth((v - a) / (b - a));
  const windowed = (t, a, b, c, d) => ramp(t, a, b) * (1 - ramp(t, c, d));
  const point = (x, y) => ({ x, y });
  const normalized = p => point(p.x / W, p.y / H);
  const mirror = (p, right) => point(right ? W - p.x : p.x, p.y);
  const pathCache = new Map();

  function shape(ctx, path, fill, stroke, width = 2) {
    let g = pathCache.get(path);
    if (!g) { g = new Path2D(path); pathCache.set(path, g); }
    if (fill) { ctx.fillStyle = fill; ctx.fill(g); }
    if (stroke) { ctx.strokeStyle = stroke; ctx.lineWidth = width; ctx.stroke(g); }
  }
  function ellipse(c, x, y, rx, ry, color, angle = 0, stroke, width = 1) {
    c.beginPath(); c.ellipse(x, y, rx, ry, angle, 0, Math.PI * 2);
    if (color) { c.fillStyle = color; c.fill(); }
    if (stroke) { c.strokeStyle = stroke; c.lineWidth = width; c.stroke(); }
  }
  function line(c, x0, y0, x1, y1, color, width) {
    c.beginPath(); c.moveTo(x0, y0); c.lineTo(x1, y1);
    c.strokeStyle = color; c.lineWidth = width; c.stroke();
  }
  function pathBetween(t, keys) {
    if (t <= keys[0][0]) return point(keys[0][1], keys[0][2]);
    for (let k = 1; k < keys.length; k++) {
      const a = keys[k-1], b = keys[k];
      if (t > b[0]) continue;
      const u = (t - a[0]) / (b[0] - a[0]), s = smooth(u);
      return point(mix(a[1], b[1], s), mix(a[2], b[2], s) - (b[3] || 0) * Math.sin(Math.PI * s));
    }
    return point(keys[keys.length-1][1], keys[keys.length-1][2]);
  }
  const purse = point(225.6, 301.3);
  const contact = point(480, 250.2);
  const givePath = [
    [0,318,250],[.13,201,294,7],[.19,201,294],[.27,223,271,4],[.32,227,272],
    [.49,431,248,10],[.55,450,253],[.64,450,253],[.75,386,257,2],[.92,318,250,4],[1,318,250]
  ];
  const receivePath = [
    [0,318,250],[.27,318,250],[.44,413,257,4],[.53,457,256],[.65,457,256],
    [.77,357,254,9],[.88,203,294,4],[.93,203,294],[1,318,250,6]
  ];
  const passPath = [[0,318,250],[.28,326,250,2],[.53,346,246,3],[.70,346,246],[.92,318,250],[1,318,250]];

  // Coordinates for the tactile sequence and the controls that sit on the illustrated counter.
  function sequence(phase, progress, amount = 1) {
    const t = clamp(Number(progress) || 0);
    const active = phase === "investment" || phase === "repayment";
    const rightGives = phase === "repayment";
    const isEmpty = amount <= 0;
    const giver = active ? pathBetween(t, isEmpty ? passPath : givePath) : point(318,250);
    const receiver = active ? pathBetween(t, isEmpty ? passPath : receivePath) : point(318,250);
    const donor = mirror(giver, rightGives), taker = mirror(receiver, !rightGives);
    const attachment = ramp(t, .55, .64);
    const a = mirror(point(giver.x + 30, giver.y - 11), rightGives);
    const b = mirror(point(receiver.x + 23, receiver.y - 14), !rightGives);
    return { t, active, rightGives, isEmpty, giver, receiver,
      leftWrist: rightGives ? taker : donor, rightWrist: rightGives ? donor : taker,
      coin: point(mix(a.x,b.x,attachment), mix(a.y,b.y,attachment)) };
  }
  function anchors(phase, progress, amount = 1, view) {
    if (phase && typeof phase === "object") {
      const o = phase;
      return anchors(o.phase, o.progress, o.amount, o.view);
    }
    if (view === "investor" || view === "trustee") return eyeLevel(phase, progress, amount, view).anchors;
    const s = sequence(phase, progress, amount);
    return { leftPurse: normalized(purse), rightPurse: normalized(mirror(purse, true)),
      contact: normalized(contact), coin: normalized(s.coin),
      leftWrist: normalized(s.leftWrist), rightWrist: normalized(s.rightWrist) };
  }
  const canvasViews = new WeakMap();
  function framing(canvas, view = canvasViews.get(canvas)) {
    const box = canvas.getBoundingClientRect();
    const w = box.width || canvas.clientWidth || W, h = box.height || canvas.clientHeight || H;
    const inSeat = view === "investor" || view === "trustee";
    const scale = Math.min(w / (inSeat ? 593 : 756), h / 351);
    return { w, h, scale, x: (w - W * scale) / 2, y: h - 356 * scale };
  }
  function toScreen(canvas, p) {
    const f = framing(canvas);
    return point(f.x + p.x * W * f.scale, f.y + p.y * H * f.scale);
  }

  const people = [
    {
      skin:"#b9704d", lit:"#d99568", blush:"#ae5a42", shade:"#924d3b", deep:"#653d33",
      hair:"#332d29", curlLight:"#655540", jacket:"#82a48c", seam:"#42695d", jacketLight:"#a5bda0",
      sleeve:"#7f9f87", cuff:"#c6c9a1", shirt:"#e4c69a", apron:"#496a61"
    },
    {
      skin:"#e4a47b", lit:"#f3bd90", blush:"#d18a6b", shade:"#b8785b", deep:"#925946",
      hair:"#693e30", curlLight:"#966342", jacket:"#c8785c", seam:"#8e5545", jacketLight:"#e49b79",
      sleeve:"#cc8062", cuff:"#ebb38a", shirt:"#edc597", apron:"#c59e72"
    }
  ];
  // Wardrobe belongs to the anonymous character, independently of the fitted policy.
  const coats = [
    {jacket:"#799a88", seam:"#42695d", jacketLight:"#a7bc9d", sleeve:"#7b9c86", cuff:"#c8cba2"},
    {jacket:"#ba7057", seam:"#865040", jacketLight:"#df9878", sleeve:"#c57a60", cuff:"#e8b591"},
    {jacket:"#748caa", seam:"#485d78", jacketLight:"#9faec1", sleeve:"#7089a8", cuff:"#c6c9c0"},
    {jacket:"#ac8850", seam:"#725939", jacketLight:"#d4af6b", sleeve:"#ac8950", cuff:"#dec89b"}
  ];
  const wideJaw="M-32 -30 Q-19 -47 2 -48 Q24 -48 33 -29 Q38 -13 34 3 L32 16 Q28 28 16 33 Q7 36 -2 36 Q-16 35 -28 25 L-34 7 Q-37 -14 -32 -30Z";
  const taperedJaw="M-30 -31 Q-19 -48 1 -48 Q25 -49 32 -28 Q36 -13 32 2 Q27 20 13 30 Q4 38 -2 37 Q-18 29 -29 11 Q-37 -6 -30 -31Z";
  const roundCheeks="M-33 -29 Q-22 -48 1 -48 Q26 -47 34 -28 L35 -5 Q40 14 25 26 Q15 36 0 35 Q-19 36 -30 22 Q-40 9 -35 -9Z";
  const cast = [
    [
      {...people[0], ...coats[2], cut:"sidePart", face:taperedJaw, eyeSpacing:14, eyeSize:.96,
        skin:"#dfab83", lit:"#f0c7a3", blush:"#d9997c", shade:"#c08b69", deep:"#785043", hair:"#3f3430", curlLight:"#797063"},
      {...people[0], ...coats[1], cut:"beard", face:wideJaw, eyeSpacing:17, eyeSize:1.06,
        skin:"#9b644d", lit:"#be8968", blush:"#aa705c", shade:"#89533e", deep:"#5a342d", hair:"#494348", curlLight:"#b5aba2"}
    ],
    [
      {...people[1], ...coats[0], cut:"bob", face:taperedJaw, eyeSpacing:15, eyeSize:.95,
        skin:"#deb487", lit:"#f0cda4", blush:"#d99e80", shade:"#bd8e69", deep:"#815442", hair:"#302c33", curlLight:"#70636a", apron:"#aa9272"},
      {...people[1], ...coats[1], cut:"puff", face:roundCheeks, eyeSpacing:16, eyeSize:1.08,
        skin:"#ad7050", lit:"#c99169", blush:"#b87559", shade:"#945b43", deep:"#613b32", hair:"#352b2a", curlLight:"#655046", apron:"#b19879"},
      {...people[1], ...coats[2], cut:"braid", face:wideJaw, eyeSpacing:15, eyeSize:.95,
        skin:"#e8b8a0", lit:"#f4ceb2", blush:"#dfa48e", shade:"#ca9780", deep:"#82584b", hair:"#8a8182", curlLight:"#d4caba", apron:"#9a9887"},
      {...people[1], ...coats[3], cut:"waves", face:taperedJaw, eyeSpacing:14, eyeSize:1.07,
        skin:"#d99a73", lit:"#efba8c", blush:"#d48e70", shade:"#b97c59", deep:"#754838", hair:"#854b38", curlLight:"#bf8060", apron:"#b89472"}
    ]
  ];

  // Fixed pigment marks add the slight irregularities of an ink-and-gouache print.
  const flecks = Array.from({ length: 45 }, (_, i) => {
    const hash = n => (Math.sin(n * 183.71 + 22.93) * 758.67) % 1;
    return [Math.abs(hash(i+2)),Math.abs(hash(i+117))];
  });
  function blinkAt(clock, right) {
    const cycle = (Math.max(0,clock) + (right ? 1.5 : 0.2)) % (right ? 4.16 : 4.87);
    return cycle > 3.78 && cycle < 3.99 ? Math.sin(Math.PI*(cycle-3.78)/.21) : 0;
  }
  function pose(s, right, clock, still) {
    const g = s.rightGives === right, t = s.t, a = s.active;
    const activeWeight = a && !s.isEmpty ? 1 : 0;
    const reach = g ? windowed(t,.29,.53,.66,.89) : windowed(t,.27,.51,.66,.84);
    const dip = g ? windowed(t,.035,.14,.27,.38) : windowed(t,.72,.86,.94,1);
    const count = g && !s.isEmpty ? windowed(t,.18,.24,.30,.34) * Math.sin((t-.18)*81) : 0;
    const nod = a ? windowed(t,.67,.78,.88,.96) : 0;
    const smile = a && !s.isEmpty ? (g ? .15 : .55) * windowed(t,.40,.59,.9,1) + .28 * nod : 0;
    const breathe = still ? 0 : Math.sin(clock*1.62 + (right ? 2.1 : 0))*.70;
    const amt = s.isEmpty ? .15 : 1;
    const lean = a ? reach * 24 * amt - dip * 4 * amt : 0;
    const lookDown = a ? Math.max(dip*.94, reach*.82, nod*.28)*amt : 0;
    const glance = still ? 0 : Math.sin(clock*.9+(right?2:0))*.10;
    const grip = !a || s.isEmpty ? 0 : g ? windowed(t,.105,.19,.56,.63) : windowed(t,.56,.65,.87,.921);
    const palmOpen = !a ? .25 : s.isEmpty ? .40 : g ? .12 + .65 * windowed(t,.59,.66,.77,.89) : .28 + .65 * windowed(t,.26,.51,.57,.69);
    const wrist = a ? (g ? s.giver : s.receiver) : point(318,250);
    return { lean, dip: dip*activeWeight, nod, smile, breathe, gaze: lookDown + glance, reach:reach*amt,
      grip,palmOpen,wrist,blink: still ? 0 : blinkAt(clock,right),count, g, t, right };
  }

  // Hair silhouettes, individual curls, and a tied kerchief distinguish the two neighbors.
  function backHair(c, p, right) {
    if (!right) {
      shape(c,"M-29 28 C-43 20 -47 1 -44 -21 C-47 -30 -42 -44 -33 -50 C-30 -63 -17 -68 -7 -65 C3 -74 16 -71 22 -64 C36 -64 46 -52 44 -41 C45 -31 39 -27 33 -27 L8 -18 L-13 17 L-18 36Z",p.hair,outline,2.4);
      [[-36,-29,10],[-29,-45,12],[-15,-57,12],[0,-61,12],[15,-59,10],[30,-53,9],[-39,-8,7]].forEach(([x,y,r])=>{
        ellipse(c,x,y,r,r*.9,p.hair);
        c.beginPath(); c.arc(x,y,r*.68,3.45,5.22); c.strokeStyle=p.curlLight; c.lineWidth=1.5;c.stroke();
      });
    } else {
      shape(c,"M-23 35 C-47 27 -47 13 -46 -8 C-54 -31 -42 -54 -20 -60 C6 -68 26 -56 37 -40 C46 -19 34 3 17 21Z",p.hair,outline,2.2);
      ellipse(c,-43,-15,21,24,p.hair,-.24,outline,2);
      shape(c,"M-56 -24 Q-64 -10 -52 0 M-48 -28 Q-55 -19 -51 -13 M-46 -6 Q-39 -8 -34 -17",null,p.curlLight,2);
      shape(c,"M-46 -33 C-53 -47 -64 -50 -66 -46 Q-65 -33 -49 -26 Q-63 -28 -68 -19 Q-54 -15 -42 -27Z","#bd9560",outline,1.8);
    }
  }
  function eye(c,x,y,size,gaze,blink,far,p) {
    c.save(); c.translate(x,y); c.scale(size,size);
    const h = Math.max(.15,(1-blink)*(far? 3.1:4.1));
    c.beginPath(); c.moveTo(-6.9,0); c.quadraticCurveTo(-.6,-h*1.16,6.1,-.20);
    c.quadraticCurveTo(.9,h*1.1,-6.9,0); c.closePath(); c.fillStyle="#f3d4a6";c.fill();
    c.save(); c.clip(); ellipse(c,1.95 + gaze*.5,gaze*2.65,2.3,3.2,p.hair);
    if(blink<.75)ellipse(c,2.4+gaze*.5,gaze*2.65-.8,.52,.48,"#ffe6b5");
    c.restore(); c.beginPath();c.moveTo(-7,0);c.quadraticCurveTo(-1,-h*1.15,6.4,-.2);
    c.strokeStyle=outline;c.lineWidth=1.8;c.stroke();c.restore();
  }
  function head(c,p,a) {
    const right = a.right, gaze = clamp(a.gaze,-.15,1);
    c.save(); c.translate(239+a.lean*1.12,94+a.breathe+a.dip*3+a.nod*2.9);
    c.rotate((a.dip*8 + a.reach*4.6 + a.nod*3.5 + (right ? -1.1 : -.2))*Math.PI/180);
    backHair(c,p,right);
    shape(c,"M-22 12 C-17 30 -19 44 -24 49 Q-9 62 9 55 L16 41 L10 18Z",p.skin,outline,2.1);
    shape(c,"M-18 20 Q-6 40 13 38 L11 47 Q-6 50 -17 40Z",p.shade);
    shape(c,"M-27 -31 C-23 -45 6 -55 23 -43 C33 -37 37 -26 37 -16 Q37 -6 40 -1 L46 7 Q47 11 40 13 L37 13 Q38 20 36 23 Q35 34 24 38 C13 42 -1 35 -10 28 L-23 16 Q-34 8 -34 -4Z",p.skin,outline,2.15);
    shape(c,"M8 -43 Q29 -44 35 -21 L34 -11 Q26 -22 21 -18 C10 -16 8 -5 14 4 Q5 10 -7 3 Q-8 -14 8 -43Z",p.lit);
    shape(c,"M-28 1 Q-21 11 -17 20 Q-11 29 -1 30 Q10 42 24 36 Q16 45 1 38 Q-20 30 -28 15Z",p.shade);
    shape(c,"M32 -10 Q34 -2 41 7 Q43 9 39 11",null,p.deep,1.45);
    shape(c,"M8 8 Q18 5 25 9 Q16 19 6 15Z",p.blush);
    ellipse(c,-24,-1,8.2,11.6,p.skin,-.3,outline,1.8);
    shape(c,"M-28 -4 Q-24 -9 -21 -1 Q-25 0 -22 4",null,p.deep,1.35);
    if(!right){
      shape(c,"M-30 -34 C-28 -47 -5 -57 16 -53 Q38 -54 40 -40 Q38 -33 31 -32 Q25 -36 23 -41 Q23 -32 13 -30 Q8 -28 5 -33 Q0 -23 -8 -25 Q-8 -14 -17 -11 L-18 -2 L-23 -5 L-26 -18Z",p.hair,outline,1.6);
      shape(c,"M-19 -34 Q-12 -42 -7 -38 M-5 -47 Q2 -51 7 -47 M12 -44 Q19 -47 23 -43",null,p.curlLight,1.5);
      shape(c,"M13 17 Q20 14 25 16 L32 16 L35 19 Q28 18 24 20 Q19 18 13 19Z",p.hair);
      [[-10,21],[-7,24],[-3,26],[1,28],[6,30],[13,31],[18,32]].forEach(([x,y])=>line(c,x,y,x+1,y-2,p.deep,.85));
    } else {
      shape(c,"M-29 -30 Q-15 -45 6 -50 Q31 -53 38 -36 Q37 -28 34 -27 Q27 -38 21 -39 Q3 -25 -9 -24 Q-12 -12 -21 -10 L-23 -3 L-27 -9Z",p.hair,outline,1.7);
      shape(c,"M-40 -33 C-29 -56 -9 -64 9 -59 Q20 -57 29 -50 L24 -44 Q13 -50 1 -48 C-16 -48 -30 -36 -37 -24Z","#d6b57a",outline,1.6);
      shape(c,"M-34 -36 Q-19 -54 0 -55 M5 -54 L13 -52",null,"#f0d197",2.1);
      ellipse(c,-23,8.7,2.4,2.9,"#f1c773",0,"#72503b",1);
      shape(c,"M-1 11 Q2 10 5 11 M0 13 L1 13 M4 14 L5 14",null,p.deep,.75);
    }
    const browShift = (a.g ? .6 : -1)*a.reach;
    c.save();c.translate(0,browShift);
    shape(c,"M1 -14 Q6 -18 14 -15",null,p.hair, right?2.4:3.15);
    shape(c,"M25 -15 Q30 -18 34 -15",null,p.hair,right?2:2.55);
    c.restore();
    eye(c,9,-8,1,gaze,a.blink,false,p); eye(c,30,-8.7,.76,gaze,a.blink,true,p);
    c.beginPath(); c.moveTo(18,22 - a.smile*6.5);c.quadraticCurveTo(25,22.5 +a.smile*2.3,33,20.7);c.strokeStyle=p.deep;c.lineWidth=1.65;c.stroke();
    if(a.smile>.27)shape(c,"M18 18 Q16 18 16 20",null,p.shade,.9);
    shape(c,"M23 25 Q27 26 30 24",null,p.lit,1.3);
    c.restore();
  }

  // The torso pivots from the hip. The free arm rests against the counter while the other works.
  function jacket(c,p,a) {
    c.save();
    c.translate(234,287+a.breathe*.45);
    c.transform(1,0,-a.lean/143,1,0,0);
    shape(c,"M-55 -111 C-56 -129 -43 -142 -24 -148 L-10 -155 Q2 -145 16 -148 L37 -142 C54 -139 61 -121 67 -99 L71 -38 L78 22 Q19 33 -61 22 L-60 -38Z",p.jacket,outline,2.7);
    shape(c,"M-54 -101 Q-39 -122 -31 -141 L-14 -145 L-8 -110 L-23 -77 L-29 20 L-59 20Z",p.seam);
    shape(c,"M-18 -145 L-1 -153 L17 -143 L32 -137 L22 -81 L3 -75Z",p.shirt,outline,1.5);
    if(!a.right) {
      shape(c,"M-24 -147 L-8 -151 L6 -117 L2 -86 L-5 -109 L-15 -119 L-28 -124Z",p.jacketLight,outline,1.8);
      shape(c,"M9 -149 L22 -147 L29 -133 L22 -122 L10 -110 L5 -118Z",p.jacketLight,outline,1.7);
      shape(c,"M-19 -143 Q-4 -132 9 -139 L17 -133 L1 -117 L-6 -119 L-17 -132Z","#c68e52",outline,1.5);
      shape(c,"M1 -119 L8 -116 L3 -97 L-4 -100Z","#d8a25e",outline,1.2);
      shape(c,"M5 -101 L8 -40 L11 21 M27 -79 L49 -77 L45 -57 Q35 -51 27 -58Z",null,p.seam,1.7);
      for(const y of [-63,-37,-11]) ellipse(c,9,y,1.8,1.8,"#d6be84",0,p.seam,.8);
      shape(c,"M-49 -8 Q-34 -6 -26 -10 M25 6 L44 4",null,p.jacketLight,1.25);
    }else{
      shape(c,"M-25 -147 Q-14 -145 -1 -133 Q16 -134 19 -145 L29 -141 L28 -125 Q15 -117 3 -118 Q-13 -119 -26 -137Z",p.jacketLight,outline,1.45);
      shape(c,"M-22 -140 L-17 -142 L-8 -97 L23 -99 L31 -139 L37 -137 L31 -93 Q35 -66 57 25 L-35 25 L-13 -95Z",p.apron,outline,1.9);
      shape(c,"M-11 -91 L26 -93 M-10 -57 Q4 -52 21 -55 L19 -34 Q7 -27 -9 -36Z",null,"#886b52",1.7);
      for(let i=0;i<6;i++) line(c,-12+i*7,-80,-22+i*12,17,"#d8b589",1.1);
      shape(c,"M-14 -95 L24 -97",null,"#efc799",2);
    }
    // A relaxed secondary sleeve and the visible hand resting on the near edge.
    shape(c,"M-46 -130 Q-61 -129 -69 -105 Q-79 -78 -82 -50 Q-85 -34 -72 -24 Q-59 -16 -39 -12 L-16 -7 L-12 -21 L-46 -38 Q-48 -62 -36 -94",p.jacket,outline,2.3);
    shape(c,"M-79 -49 Q-73 -42 -66 -43 M-68 -62 L-59 -63 M-52 -39 Q-46 -36 -39 -36",null,p.seam,1.8);
    shape(c,"M-29 -29 L-12 -23 L-16 -6 L-33 -11Z",p.cuff,outline,1.7);
    shape(c,"M-13 -22 Q-3 -21 6 -18 L20 -14 Q24 -12 21 -10 L11 -10 L22 -8 Q25 -6 21 -5 L9 -6 L19 -3 Q22 -1 18 0 L3 -2 L-6 -4 Q-15 -4 -17 -10Z",p.skin,outline,1.65);
    shape(c,"M-7 -16 Q0 -16 9 -12",null,p.lit,1.5);
    c.restore();
  }

  // Solve a two-link arm on its lower elbow branch. The shoulder follows the leaning jacket.
  function arm(c,p,a) {
    const shoulder = point(278 + a.lean*.84,164+a.breathe*.5);
    const w = a.wrist, dx=w.x-shoulder.x,dy=w.y-shoulder.y,len=Math.hypot(dx,dy);
    const upper=87, fore=94, reach=Math.min(upper+fore-1,len);
    const expansion=Math.max(0,len-reach)/2;
    const l1=upper+expansion,l2=fore+expansion;
    const u=dx/len,v=dy/len,k=(len*len+l1*l1-l2*l2)/(2*len);
    const lift=Math.sqrt(Math.max(1,l1*l1-k*k));
    const elbow=point(shoulder.x+k*u-lift*v,shoulder.y+k*v+lift*u);
    function limb(start,end,body) {
      const L=Math.hypot(end.x-start.x,end.y-start.y);
      c.save(); c.translate(start.x,start.y); c.rotate(Math.atan2(end.y-start.y,end.x-start.x));
      if(body==="upper"){
        c.beginPath(); c.moveTo(-7,-15);c.bezierCurveTo(0,-25,19,-23,33,-17);
        c.quadraticCurveTo(L-8,-13,L+3,-14); c.quadraticCurveTo(L+15,-7,L+10,7);
        c.quadraticCurveTo(L+7,15,L-3,16); c.quadraticCurveTo(28,18,1,20);
        c.quadraticCurveTo(-14,17,-7,-15);c.fillStyle=p.sleeve;c.fill();c.strokeStyle=outline;c.lineWidth=2.25;c.stroke();
        c.beginPath();c.moveTo(6,-16);c.quadraticCurveTo(22,-18,35,-12);c.strokeStyle=p.jacketLight;c.lineWidth=3;c.stroke();
        for(const [u0,v0] of flecks.slice(0,18)){const x=6+u0*(L-14),y=-11+v0*23;line(c,x,y,x+1.9,y+.35,p.jacketLight,.72);}
      }else{
        c.beginPath();c.moveTo(-3,-13);c.quadraticCurveTo(10,-17,L*.42,-13);
        c.quadraticCurveTo(L*.7,-11,L,-7);c.lineTo(L,6);c.quadraticCurveTo(L*.7,7,L*.43,11.4);
        c.quadraticCurveTo(15,17,-4,13);c.quadraticCurveTo(-14,9,-11,0);c.quadraticCurveTo(-11,-8,-3,-13);
        c.fillStyle=p.skin;c.fill();c.strokeStyle=outline;c.lineWidth=2.1;c.stroke();
        c.beginPath();c.moveTo(6,-9);c.quadraticCurveTo(28,-13,L-6,-5);c.lineTo(L-5,-2);
        c.quadraticCurveTo(30,-5,9,-3);c.closePath();c.fillStyle=p.lit;c.fill();
        c.beginPath();c.moveTo(-7,-13);c.lineTo(12,-15);c.lineTo(17,13);c.lineTo(-1,17);
        c.quadraticCurveTo(-11,10,-8,4);c.lineTo(-9,-6);c.closePath();c.fillStyle=p.cuff;c.fill();c.strokeStyle=outline;c.lineWidth=1.75;c.stroke();
        line(c,9,-11,13,10,p.seam,1.3);
      }
      c.restore();
    }
    limb(shoulder,elbow,"upper");limb(elbow,w,"forearm");
  }

  // Draw the palm behind the money, then its thumb and curled fingertips over the near edge.
  function hand(c,p,a,front) {
    const {wrist:w,grip,palmOpen} = a;
    const open = palmOpen * (1-grip);
    c.save();c.translate(w.x,w.y);
    const tilt = a.count*2.5;
    c.rotate(tilt*Math.PI/180);
    if(!front){
      c.beginPath();c.moveTo(-2,-7);c.quadraticCurveTo(6,-10,12,-10);
      c.quadraticCurveTo(16,-12-grip*2.4,20,-10-grip*2);c.quadraticCurveTo(25,-9,31+open*7,-10-open*4);
      c.quadraticCurveTo(35+open*6,-9-open*3,32+open*4,-6);c.quadraticCurveTo(28,-3,21,-2);
      c.lineTo(28+open*9,-3-open*1.5);c.quadraticCurveTo(34+open*6,-4,34+open*4,0);
      c.quadraticCurveTo(34,3,28,4);c.quadraticCurveTo(28,9,18,10);c.quadraticCurveTo(7,11,-2,6);
      c.fillStyle=p.skin;c.fill();c.strokeStyle=outline;c.lineWidth=1.7;c.stroke();
      shape(c,"M0 -4 Q7 -8 13 -7 Q15 -4 9 2Z",p.lit);
    } else {
      const fx=26+open*9-grip*1.6,fy=3-grip*2;
      c.beginPath();c.moveTo(3,5);c.quadraticCurveTo(9,7,15,7);
      c.quadraticCurveTo(22,7,fx,fy);c.quadraticCurveTo(fx+3,fy-2,fx+2,fy-4);
      c.quadraticCurveTo(fx+1,fy-5,fx-2,fy-4);c.lineTo(18,1);c.quadraticCurveTo(13,1,10,1);
      c.fillStyle=p.skin;c.fill();c.strokeStyle=p.deep;c.lineWidth=1.25;c.stroke();
      c.beginPath();c.moveTo(7,-4);c.quadraticCurveTo(11,-8,16,-9);
      c.lineTo(21-open*5,-12-grip*1.6-open*2);c.quadraticCurveTo(24-open*5,-14-grip*1.7-open*2,26-open*5,-12.1-grip*1.7-open);
      c.quadraticCurveTo(28-open*5,-9-grip*1.7-open,25-open*5,-7-grip*1.6);c.lineTo(18,-2);c.quadraticCurveTo(15,1,11,1);
      c.fillStyle=p.skin;c.fill();c.strokeStyle=outline;c.lineWidth=1.55;c.stroke();
      line(c,20-open*5,-9.7-grip*1.5-open,23.5-open*5,-11.8-grip*1.5-open,p.lit,1.7);
      line(c,10,7.1,14,8.1,p.shade,1);
    }
    c.restore();
  }

  function table(c,f) {
    const left=(-f.x/f.scale)-2,right=(f.w-f.x)/f.scale+2;
    // A slim foreground counter also grounds the actors when the backdrop has not loaded yet.
    const grad=c.createLinearGradient(0,286,0,359);
    grad.addColorStop(0,"#9e6e50");grad.addColorStop(.33,"#80553e");grad.addColorStop(.72,"#714e3c");
    grad.addColorStop(1,"#473a30");c.fillStyle=grad;c.fillRect(left,286,right-left,82);
    line(c,left,286,right,286,"#533e31",2); line(c,left,288,right,288,"#c58c61",1.3);
    for(let i=0;i<28;i++){const x=left+(i*.61803398875%1)*(right-left), y=296+(i*.41421356237%1)*47;
      const length=15+30*(i*.7548%1);
      c.beginPath();c.moveTo(x,y);c.quadraticCurveTo(x+length*.4,y+1.3,x+length,y+.2);
      c.lineWidth=.8;c.strokeStyle=i%3?"rgba(68,46,33,.36)":"rgba(239,184,135,.29)";c.stroke();}
    line(c,left,341,right,341,"#624330",2.1);line(c,left,343,right,343,"#ac7650",1);
  }
  function pouch(c,p,right) {
    c.save();c.translate(purse.x,purse.y);
    ellipse(c,0,13,39,7,"rgba(37,33,27,.32)");
    const bag=right?"#a65643":"#566b54",side=right?"#793f35":"#394d40",trim=right?"#d1926c":"#8f9b71";
    shape(c,"M-24 -9 Q-23 -16 -18 -16 L17 -16 Q24 -16 25 -9 L32 5 Q37 16 22 19 Q2 22 -22 18 Q-35 16 -31 6Z",bag,outline,2.2);
    shape(c,"M-28 -1 Q-18 2 -19 14 Q-7 20 14 19 Q-16 24 -27 17 Q-37 14 -28 -1Z",side);
    shape(c,"M-26 -9 Q-25 -18 -18 -19 Q0 -25 20 -18 Q25 -16 27 -9 Q7 -3 -12 -5Z",trim,outline,1.7);
    shape(c,"M-20 -12 Q-5 -21 19 -14 Q11 -8 -17 -10Z","#3e352e",outline,1.3);
    shape(c,"M-18 -12 Q-14 -17 -7 -15 M2 -15 Q8 -18 14 -14",null,"#e4b568",1.6);
    shape(c,"M-17 10 Q-11 13 -4 13 M14 4 L22 0 M-20 -4 L-18 1",null,trim,1.35);
    c.restore();
  }
  function money(c,s,amount) {
    if(!s.active || amount<=0 || s.t<.142 || s.t>.914) return;
    const emerging = Math.min(ramp(s.t,.142,.197),1-ramp(s.t,.875,.914));
    if(emerging<=0)return;
    const a=s.coin,v=String(amount),radius = v.length>3?17:14.8;
    c.save();c.translate(a.x,a.y);
    c.scale(.24+.76*emerging,.18+.82*emerging);
    const count=amount<2?1:amount<5?2:3; // A coin face carries the exact value of the whole bundle.
    for(let i=count-1;i>=0;i--){
      const ox=(s.rightGives?1:-1)*i*2.5,oy=i*2;
      ellipse(c,ox,oy,radius,12.8,"#b17a43",-.10,"#67492e",1.45);
      ellipse(c,ox,oy-1.5,radius,12.65,i?"#dbac63":"#ebbd70",-.10,"#735231",1.2);
    }
    ellipse(c,0,-1.6,radius-2.8,10.1,"#f2c87f",-.10,"#c59652",1);
    shape(c,"M-8 -6 Q-4 -10 0 -10",null,"#ffde9c",1.3);
    c.fillStyle="#59462f";c.textAlign="center";c.textBaseline="middle";
    c.font="bold "+(v.length>3?9.5:v.length>2?11:14.2)+"px Georgia, serif";c.fillText(v,0,-2.4,2*radius-3);
    c.restore();
  }
  // In the player's seat, the far edge of the counter is a different depth plane.
  // These paths describe the contact point of each palm, so both hands own the same
  // physical coin position during the handover even as their apparent size changes.
  const nearPurse=point(259,319), farPurse=point(685,202), meeting=point(499,228);
  const nearPalm=point(395,280), farPalm=point(574,207);
  const nearGiving = [[0,395,280],[.12,259,296,4],[.195,259,296],[.28,322,267,6],
    [.32,324,267],[.49,484,230,8],[.55,499,228],[.64,499,228],[.79,423,265,5],[.94,395,280],[1,395,280]];
  const farTaking = [[0,574,207],[.26,574,207],[.45,520,220,4],[.53,499,228],[.65,499,228],
    [.76,556,212,7],[.88,685,187,2],[.935,685,187],[1,574,207,5]];
  const farGiving = [[0,574,207],[.12,685,187,6],[.195,685,187],[.28,622,180,4],
    [.32,620,180],[.49,509,222,5],[.55,499,228],[.64,499,228],[.80,555,211,3],[.94,574,207],[1,574,207]];
  const nearTaking = [[0,395,280],[.26,395,280],[.44,474,242,7],[.53,499,228],[.65,499,228],
    [.77,412,258,6],[.88,259,296,4],[.935,259,296],[1,395,280,6]];
  const nearPass=[[0,395,280],[.30,394,278],[.52,424,264,3],[.70,424,264],[.94,395,280],[1,395,280]];
  const farPass=[[0,574,207],[.30,574,207],[.52,552,211,3],[.70,552,211],[.94,574,207],[1,574,207]];
  const handScale = y => clamp(.87+(y-190)*.0066,.82,1.74);
  function eyeLevel(phase, progress, amount, view) {
    const s=sequence(phase,progress,amount), flip=view==="trustee", t=s.t;
    const ownGives=phase==="repayment"?flip:!flip;
    const plan=(isNear,gives,rest,give,take,pass)=>{
      const palm=s.active?pathBetween(t,s.isEmpty?pass:gives?give:take):rest;
      const k=handScale(palm.y);
      const engage=s.active&&!s.isEmpty?windowed(t,.02,.14,.927,.99):0;
      const fingers=mix(26,gives?30:23,engage),height=mix(8,gives?11:14,engage);
      const dir=isNear?1:-1;
      return {palm,w:point(palm.x-dir*fingers*k,palm.y+height*k),k,gives};
    };
    const near=plan(true,ownGives,nearPalm,nearGiving,nearTaking,nearPass);
    const far=plan(false,!ownGives,farPalm,farGiving,farTaking,farPass);
    const g=ownGives?near:far, h=ownGives?far:near, release=ramp(t,.55,.64);
    const coin=point(mix(g.palm.x,h.palm.x,release),mix(g.palm.y,h.palm.y,release));
    const n=p=>normalized(mirror(p,flip)),ownBag=n(nearPurse),partnerBag=n(farPurse);
    const ownW=n(near.w),peerW=n(far.w);
    return {s,flip,near,far,coin,ownGives,anchors:{
      ownPurse:ownBag,partnerPurse:partnerBag,ownWrist:ownW,partnerWrist:peerW,
      ownPalm:n(near.palm),partnerPalm:n(far.palm),ownHand:n(near.palm),partnerHand:n(far.palm),
      leftPurse:flip?partnerBag:ownBag,rightPurse:flip?ownBag:partnerBag,
      leftWrist:flip?peerW:ownW,rightWrist:flip?ownW:peerW,coin:n(coin),
      contact:n(meeting),partnerFace:n(point(498,73))}};
  }
  function seatPose(s,who,clock,still) {
    const a=pose(s,s.rightGives===who.gives,clock,still);
    return {...a, wrist:point(0,0)};
  }
  // Each silhouette has a back layer behind the neck and a front layer framing the eyes.
  const hairArt = {
    bob: {
      back:"M-41 30 Q-45 9 -43 -20 Q-45 -58 -11 -60 Q26 -68 39 -43 Q50 -16 41 30 Q21 39 -1 36 Q-25 40 -41 30Z",
      front:"M-37 17 Q-47 -10 -39 -36 Q-29 -64 0 -60 Q33 -63 41 -36 Q47 -11 32 22 L29 5 L31 -18 Q16 -16 9 -21 L7 -17 L-5 -20 L-10 -18 L-21 -22 L-27 -25 Q-26 1 -34 23Z",
      ink:"M-31 -31 Q-31 -45 -17 -52 M-16 -25 Q-18 -43 -9 -51 M-4 -24 Q1 -42 1 -48 M9 -25 L11 -42 M31 -13 Q38 -27 34 -39"
    },
    puff: {
      back:"M-39 9 Q-46 -9 -38 -32 Q-29 -55 -5 -55 Q23 -57 35 -38 Q46 -20 36 8 L29 16 L-27 18Z",
      front:"M-36 -5 Q-46 -22 -31 -43 Q-20 -55 1 -54 Q22 -56 35 -37 Q43 -23 34 -5 L29 -9 Q28 -22 18 -28 Q11 -24 6 -29 Q-2 -23 -8 -29 Q-17 -23 -23 -25 L-31 -6Z",
      ink:"M-29 -14 Q-32 -29 -20 -38 M-17 -30 Q-19 -36 -12 -39 M2 -33 Q-1 -39 4 -43 M19 -33 Q16 -40 21 -42 M30 -19 Q33 -26 28 -30"
    },
    braid: {
      back:"M-36 17 Q-47 -6 -38 -35 Q-29 -64 -2 -61 Q25 -62 37 -39 Q50 -15 32 23 L25 19 L-24 23Z",
      front:"M-35 -2 Q-46 -28 -29 -48 Q-16 -64 0 -58 Q17 -63 32 -46 Q45 -30 37 -5 L31 4 L28 -10 Q23 -25 4 -36 L0 -39 Q-9 -29 -21 -22 Q-30 -17 -30 -2Z",
      ink:"M-32 -15 Q-29 -31 -8 -45 M-33 -31 Q-26 -44 -10 -51 M5 -50 Q26 -45 34 -25 M9 -43 Q22 -36 27 -28"
    },
    waves: {
      back:"M-37 30 Q-50 17 -40 6 Q-54 -3 -42 -17 Q-54 -37 -34 -46 Q-27 -66 -7 -60 Q13 -73 29 -55 Q46 -52 40 -37 Q55 -24 44 -9 Q56 2 47 12 Q59 28 40 36 L29 31 L19 19 L-20 16Z",
      front:"M-38 -2 Q-48 -12 -39 -24 Q-48 -39 -30 -45 Q-25 -63 -6 -58 Q11 -71 28 -54 Q42 -52 37 -37 Q49 -19 35 -7 Q37 -21 27 -26 Q21 -29 19 -40 Q7 -24 -6 -24 Q-20 -15 -28 -23 Q-28 -8 -35 1Z",
      ink:"M-31 -32 Q-24 -44 -14 -42 Q-1 -41 10 -51 M-17 -28 Q-7 -27 2 -37 M20 -46 Q23 -35 33 -32 M34 17 Q42 11 39 3 M-39 17 Q-45 10 -38 4"
    },
    sidePart: {
      back:"M-36 12 Q-40 5 -40 -14 L-38 -37 Q-39 -50 -22 -54 Q-5 -63 9 -55 Q27 -64 39 -51 Q47 -39 34 -31 L35 7 L30 12 L-29 15Z",
      front:"M-35 3 L-39 -27 Q-45 -49 -25 -52 Q-11 -61 5 -55 Q20 -62 33 -54 Q43 -54 45 -46 Q46 -36 30 -31 Q11 -25 -10 -30 L-22 -32 Q-22 -20 -31 -15 L-31 5Z",
      ink:"M-32 -34 Q-31 -43 -22 -45 M-18 -38 Q-2 -46 12 -41 Q25 -39 36 -47 M-12 -33 Q5 -37 14 -34 M32 -21 L33 -10"
    },
    beard: {
      back:"M-37 8 Q-42 -12 -37 -33 Q-35 -49 -17 -54 Q7 -62 23 -50 Q40 -43 40 -20 L36 10 L30 14 L-30 16Z",
      front:"M-37 -1 Q-43 -26 -32 -42 Q-23 -53 -5 -54 Q14 -58 28 -46 Q42 -37 39 -14 L34 2 L30 -2 L29 -23 Q16 -34 4 -34 Q-13 -36 -26 -26 L-31 1Z",
      ink:"M-31 -29 L-24 -37 M-24 -35 L-18 -41 M-13 -42 L-6 -46 M0 -45 L5 -47 M11 -43 L15 -44 M20 -40 L25 -36 M29 -34 L32 -30"
    }
  };
  function backCastHair(c,p) {
    if(p.cut==="puff") {
      c.save();c.translate(-9,22);
      shape(c,"M-35 -38 Q-51 -40 -46 -53 Q-56 -62 -44 -71 Q-46 -84 -30 -84 Q-23 -95 -10 -87 Q3 -92 10 -80 Q25 -78 19 -64 Q27 -50 12 -44Z",p.hair,outline,2);
      shape(c,"M-41 -60 Q-47 -70 -37 -72 M-29 -77 Q-21 -84 -13 -77 M-7 -73 Q3 -80 8 -69 M-37 -50 Q-43 -55 -37 -59",null,p.curlLight,1.8);
      shape(c,"M-34 -44 Q-11 -61 9 -54 L7 -47 Q-13 -51 -30 -36Z",p.cuff,outline,1.4);
      c.restore();
    }
    shape(c,hairArt[p.cut].back,p.hair,outline,2);
    if(p.cut==="braid"){
      shape(c,"M30 -8 Q47 -3 39 9 Q52 16 42 27 Q51 37 40 44 Q44 52 35 61 L28 55 Q25 45 32 40 Q23 30 31 23 Q20 12 28 6Z",p.hair,outline,1.7);
      shape(c,"M32 7 Q39 10 38 15 M31 23 Q38 25 38 30 M32 40 Q38 42 37 46",null,p.curlLight,2);
      line(c,30,53,38,55,p.cuff,3.8);
    }
  }
  function faceDetails(c,p) {
    shape(c,hairArt[p.cut].front,p.hair,outline,1.8);
    shape(c,hairArt[p.cut].ink,null,p.curlLight,1.55);
    if(p.cut==="beard"){
      shape(c,"M-34 -1 Q-32 16 -19 21 Q-13 16 -6 15 Q0 12 9 16 L17 19 Q27 17 34 -2 L33 16 Q29 35 9 39 L-4 40 Q-23 38 -31 26 L-36 8Z",p.hair,outline,1.35);
      shape(c,"M-20 20 Q-14 29 -7 29 M-14 28 L-8 32 M6 31 L12 28 M16 25 L21 21",null,p.curlLight,1.5);
      shape(c,"M-14 18 Q0 12 15 18 L14 24 Q2 28 -12 24Z",p.skin);
    }
    if(p.cut==="puff"){
      for(const x of [-35,35]) ellipse(c,x,13,3.5,5.2,null,0,"#e9bf74",2);
    }
    if(p.cut==="waves"){
      for(const [x,y] of [[-23,5],[-20,8],[-17,5],[-13,8],[12,7],[17,5],[20,8],[24,5]]) ellipse(c,x,y,.8,.65,p.deep);
    }
  }
  function portrait(c,p,a,isTrustee,expression) {
    c.save();
    const lean=a.reach*3.8, look=a.gaze, follow=look*.65+a.dip*1.9;
    c.translate(497+lean,78+a.breathe+a.dip*3+a.nod*2.4);
    c.rotate((a.dip*2.9+a.reach*2.4-a.nod*1.7)*Math.PI/180);
    // A little foreshortening lets the head dip toward the hands without hiding either eye.
    c.scale(1+lean*.001,1-look*.035);
    if(p.cut){
      backCastHair(c,p);
    }else if(isTrustee){
      ellipse(c,31,-18,16,22,p.hair,-.25,outline,1.8);
      shape(c,"M25 -28 Q37 -46 52 -40 Q47 -28 36 -23 Q52 -26 57 -16 Q43 -12 30 -19Z","#c99667",outline,1.5);
      shape(c,"M-35 7 Q-47 -16 -36 -39 Q-29 -60 -5 -61 Q19 -66 37 -46 Q49 -28 36 9 L26 20 L-25 23Z",p.hair,outline,2.1);
    } else {
      shape(c,"M-36 13 Q-44 2 -42 -12 Q-50 -27 -41 -37 Q-42 -47 -32 -50 Q-26 -62 -14 -60 Q-3 -69 6 -62 Q21 -66 28 -54 Q42 -53 41 -39 Q48 -29 40 -14 L39 9 L30 22 L-30 25Z",p.hair,outline,2.1);
    }
    shape(c,"M-16 20 L-18 43 L-22 47 Q-7 62 14 49 L23 42 L17 21Z",p.skin,outline,1.7);
    shape(c,"M-16 22 Q-3 36 18 25 L18 35 Q6 44 -16 36Z",p.shade);
    ellipse(c,-34,0,6.6,10.1,p.skin,-.23,outline,1.5);ellipse(c,34,-1,6.4,10,p.skin,.19,outline,1.5);
    shape(c,"M-37 -3 Q-34 -5 -33 3 M34 -4 Q36 -4 37 -2",null,p.deep,1);
    shape(c,p.face || "M-30 -30 Q-18 -48 3 -48 Q25 -48 32 -30 Q37 -17 33 -1 L31 11 Q28 24 15 31 Q3 37 -10 31 Q-24 26 -30 13 Q-36 0 -33 -14Z",p.skin,outline,1.9);
    shape(c,"M-5 -42 Q10 -46 24 -34 Q30 -26 30 -15 Q22 -25 14 -17 Q8 -14 8 -2 Q6 4 0 6 L-5 4 Q0 -3 -4 -12 Q-8 -21 -15 -20 Q-18 -30 -5 -42Z",p.lit);
    shape(c,"M-31 4 Q-29 21 -11 29 Q5 35 18 27 Q8 37 -6 34 Q-25 30 -31 11Z",p.shade);
    shape(c,"M-27 5 Q-21 1 -13 6 Q-19 13 -26 10Z M13 5 Q19 0 27 5 Q24 12 15 11Z",p.blush);
    if(p.cut){
      faceDetails(c,p);
    }else if(isTrustee){
      shape(c,"M-36 -13 Q-41 -42 -20 -51 Q9 -65 32 -39 L35 -17 Q24 -23 19 -37 Q6 -21 -10 -19 Q-19 -17 -26 -12 L-29 -1 L-33 -4Z",p.hair,outline,1.7);
      shape(c,"M-35 -30 Q-26 -58 -2 -58 Q20 -59 31 -46 L28 -40 Q18 -48 6 -50 Q-14 -53 -30 -27Z","#d8b17a",outline,1.5);
      shape(c,"M-27 -42 Q-16 -55 1 -55 M5 -54 Q15 -53 19 -49",null,"#efd196",1.6);
      shape(c,"M-27 -21 Q-17 -30 -9 -32 M15 -37 Q9 -30 1 -26 M27 -24 L30 -19",null,p.curlLight,1.4);
      ellipse(c,-34,9,2.35,2.9,"#edc170",0,"#835d40",.9);
      ellipse(c,33,8,2.15,2.6,"#edc170",0,"#835d40",.9);
      for(const [x,y] of [[-23,7],[-20,9],[-17,7],[17,7],[20,8],[23,6]])ellipse(c,x,y,.62,.52,p.deep);
    }else{
      shape(c,"M-37 -26 Q-41 -45 -23 -51 Q-6 -64 8 -54 Q28 -58 38 -37 Q42 -24 36 -13 L31 -6 L28 -15 Q28 -27 21 -30 Q13 -21 8 -27 Q1 -17 -8 -21 Q-12 -17 -20 -20 L-26 -13 L-29 -3 L-33 -7Z",p.hair,outline,1.5);
      [[-33,-30,7],[-26,-43,9],[-12,-50,9],[2,-51,9],[16,-47,9],[28,-38,7],[-20,-30,6],[0,-33,6]].forEach(([x,y,r])=>{
        c.beginPath();c.arc(x,y,r,3.3,5.47);c.strokeStyle=p.curlLight;c.lineWidth=1.5;c.stroke();
      });
      shape(c,"M-10 15 Q-4 11 0 14 Q7 10 12 15 L13 17 Q5 16 0 17 Q-2 16 -11 18Z",p.hair);
      for(const [x,y] of [[-23,18],[-19,22],[-15,25],[-9,28],[-2,29],[4,30],[11,28],[17,26],[22,21]])line(c,x,y,x+.8,y-1.9,p.deep,.8);
    }
    function frontEye(x,y,mirrorEye) {
      c.save();c.translate(x,y);
      if(p.eyeSize)c.scale(p.eyeSize,p.eyeSize);
      const angry=expression==="angry", cheerful=expression==="happy";
      const blink=a.blink,hh=Math.max(.25,(angry?2.5:cheerful?2.7:3.6)*(1-blink));
      c.beginPath();c.moveTo(-7,0);c.quadraticCurveTo(-.5,-hh*1.3,7.1,-.2);c.quadraticCurveTo(1.4,hh,-7,0);
      c.closePath();c.fillStyle="#f3d8ad";c.fill();c.save();c.clip();
      ellipse(c,follow,look*2.5,2.55,3.55,p.hair);
      if(blink<.7)ellipse(c,follow+.65,look*2.5-.85,.6,.51,"#fff0ca");c.restore();
      c.beginPath();c.moveTo(-7,0);c.quadraticCurveTo(-1.4,-hh*1.27,7.2,-.15);c.strokeStyle=outline;c.lineWidth=1.7;c.stroke();
      c.translate(0,-7+(mirrorEye?1:-1)*a.reach*.9);
      if(angry){
        c.scale(mirrorEye?-1:1,1);
        shape(c,"M-8 -4 Q0 -2 7 2",null,p.hair,isTrustee?2.8:3.4);
      }else if(cheerful){
        shape(c,"M-7 -2 Q0 -7 7 -2",null,p.hair,2.8);
      }else{
        shape(c,"M-7 -1 Q-2 -4 7 -2",null,p.hair,isTrustee?2.1:2.8);
      }
      c.restore();
    }
    const eyeSpacing=p.eyeSpacing || 15;
    frontEye(-eyeSpacing,-8.8+look,0);frontEye(eyeSpacing,-9.2+look,1);
    shape(c,"M0 -9 Q0 -2 -3 3 Q-5 6 -1 7 Q3 9 6 6",null,p.deep,1.25);
    if(p.cut==="braid"){
      for(const x of [-15,15])ellipse(c,x,-8,10,8,null,0,"#4c4a46",1.6);
      shape(c,"M-5 -9 Q0 -12 5 -9 M-25 -10 L-31 -13 M25 -10 L31 -13",null,"#4c4a46",1.6);
    }
    if(!p.cut){
      const sm=a.smile;
      c.beginPath();c.moveTo(-10,19-sm*3.8);c.quadraticCurveTo(1,20.5+sm*4,12,18-sm*3.9);
      c.strokeStyle=p.deep;c.lineWidth=1.65;c.stroke();shape(c,"M-4 23 Q0 24 4 22.9",null,p.lit,1.2);
    }else if(expression==="happy"){
      shape(c,"M-13 15 Q-1 19 14 13 Q11 24 3 26 Q-6 27 -13 15Z","#794439",outline,1.6);
      shape(c,"M-9 17 Q1 19 10 16 Q6 21 0 21 Q-6 21 -9 17Z","#f3d9b0");
    }else if(expression==="angry"){
      shape(c,"M-11 23 Q-1 14 12 22",null,outline,2.4);
      shape(c,"M-4 24 Q0 22 5 23",null,p.deep,1.1);
    }else if(expression==="smile"){
      shape(c,"M-12 16 Q0 25 13 15",null,p.deep,2.1);
      shape(c,"M-4 23 Q0 25 5 22",null,p.lit,1.5);
    }else{
      shape(c,"M-10 19 Q1 18.6 11 19",null,p.deep,1.8);
      shape(c,"M-4 23 Q0 24 4 23",null,p.lit,1.2);
    }
    c.restore();
  }
  function chest(c,p,a,isTrustee){
    c.save();c.translate(496+a.reach*3.2,193+a.breathe*.4);
    shape(c,"M-76 -48 Q-75 -66 -62 -72 Q-48 -80 -21 -83 L-13 -86 Q0 -77 15 -86 L33 -81 Q56 -77 67 -68 Q78 -59 79 -43 Q70 -31 66 -11 L61 29 L-61 31 L-65 -8 Q-67 -30 -76 -48Z",p.jacket,outline,2.4);
    shape(c,"M-74 -44 Q-66 -58 -57 -65 L-49 -29 L-54 30 L-61 30 L-65 -9Z",p.seam);
    if(isTrustee){
      shape(c,"M-24 -82 Q-13 -68 1 -69 Q16 -71 23 -83 L32 -80 Q23 -59 3 -58 Q-16 -57 -30 -78Z",p.jacketLight,outline,1.5);
      shape(c,"M-43 -77 L-37 -78 L-31 -46 L33 -46 L40 -76 L46 -73 L40 -40 L53 30 L-46 30 L-37 -41Z",p.apron,outline,1.65);
      for(let k=0;k<9;k++)line(c,-29+k*7,-40,-35+k*9,26,"#dec091",1);
      shape(c,"M-26 -23 Q-4 -19 20 -23 L19 -5 Q2 2 -22 -4Z",null,"#917558",1.5);
    }else{
      shape(c,"M-24 -81 L-4 -59 L10 -57 L25 -80 L38 -76 L27 -50 L10 -36 L3 -45 L-3 -37 L-27 -58 L-36 -76Z",p.jacketLight,outline,1.7);
      shape(c,"M-19 -80 Q0 -65 17 -80 L24 -75 L8 -56 L3 -52 L-3 -57 L-23 -73Z","#c89151",outline,1.5);
      shape(c,"M4 -55 L10 -54 L15 -33 L5 -35Z","#d9a466",outline,1.25);
      shape(c,"M5 -40 L8 29 M25 -38 L51 -38 L48 -22 Q39 -16 28 -23Z",null,p.seam,1.7);
      for(const y of [-26,-7,11])ellipse(c,8,y,1.6,1.6,"#d6bd88",0,p.seam,.7);
    }
    c.restore();
  }
  function perspectiveTable(c,f){
    const l=-f.x/f.scale-4,r=(f.w-f.x)/f.scale+4;
    const gr=c.createLinearGradient(0,189,0,365);
    gr.addColorStop(0,"#8e6149");gr.addColorStop(.07,"#a47754");gr.addColorStop(.55,"#99684a");gr.addColorStop(1,"#77513d");
    c.fillStyle=gr;c.fillRect(l,189,r-l,178);line(c,l,189,r,189,"#533e31",2);line(c,l,191,r,191,"#c28d65",1.2);
    for(const [j,y] of [199,213,236,273,322].entries()){
      line(c,l,y,r,y+j*.24,"rgba(75,48,36,.59)",.72+j*.22);
      line(c,l,y+1.5,r,y+1.5+j*.24,"rgba(214,156,108,.47)",.65+j*.14);
    }
    for(let i=0;i<50;i++){
      const x=l+((i*.618034)%1)*(r-l), y=194+((i*.414214)%1)*163;
      const length=9+((i*.7548)%1)*57;
      c.beginPath();c.moveTo(x,y);c.quadraticCurveTo(x+length*.45,y+1.7,x+length,y+.12);
      c.lineWidth=.7; c.strokeStyle=i%4?"rgba(83,53,40,.30)":"rgba(239,181,130,.35)";c.stroke();
    }
  }
  function nestPurse(c,location,k,p,right){
    c.save();c.translate(location.x,location.y);c.scale(k,k);c.translate(-purse.x,-purse.y);
    pouch(c,p,right);c.restore();
  }
  function limbSegment(c,from,to,widthA,widthB,color,edgeColor,highlight){
    const dx=to.x-from.x,dy=to.y-from.y, len=Math.max(1,Math.hypot(dx,dy));
    c.save();c.translate(from.x,from.y);c.rotate(Math.atan2(dy,dx));
    c.beginPath();c.moveTo(-2,-widthA);c.bezierCurveTo(len*.25,-widthA*1.20,len*.68,-widthB*.95,len,-widthB);
    c.quadraticCurveTo(len+widthB*.48,0,len,widthB);c.bezierCurveTo(len*.66,widthB*.98,len*.25,widthA*1.14,-2,widthA);
    c.quadraticCurveTo(-widthA*.68,0,-2,-widthA);c.closePath();c.fillStyle=color;c.fill();
    c.lineWidth=1.85;c.strokeStyle=edgeColor;c.stroke();
    if(highlight){c.beginPath();c.moveTo(4,-widthA*.66);c.quadraticCurveTo(len*.43,-widthA*.84,len-4,-widthB*.57);
      c.lineWidth=Math.max(1.3,widthB*.18);c.strokeStyle=highlight;c.stroke();}
    c.restore();
  }
  function oppositeArm(c,p,a,w,free){
    const sh=point(free?435:559,140+a.breathe*.53);
    const dx=w.x-sh.x,dy=w.y-sh.y,length=Math.max(1,Math.hypot(dx,dy));
    const A=free?43:50,B=free?49:57;
    const extra=Math.max(0,length-A-B+1)*.5;
    const along=(length*length+(A+extra)**2-(B+extra)**2)/(2*length);
    const out=Math.sqrt(Math.max(1,(A+extra)**2-along**2))*(free?-1:1);
    const elbow=point(sh.x+along*dx/length+out*dy/length,sh.y+along*dy/length-out*dx/length);
    limbSegment(c,sh,elbow,15,12.6,p.jacket,outline,p.jacketLight);
    limbSegment(c,elbow,w,10.5,6.9,p.skin,outline,p.lit);
    const cx=mix(elbow.x,w.x,.20),cy=mix(elbow.y,w.y,.20);
    limbSegment(c,elbow,point(cx,cy),12.4,10.9,p.cuff,outline,p.jacketLight);
  }
  function firstPersonArm(c,p,w,k,free){
    // The player's elbows are below the frame. The larger near cuff and smaller wrist
    // make a reach across the tabletop read in depth, including on a phone.
    const base=free?point(827,416):point(130,420);
    const cuffAt=free?.63:.60;
    const cuff=point(mix(base.x,w.x,cuffAt),mix(base.y,w.y,cuffAt)+5);
    const cuffEnd=point(mix(cuff.x,w.x,.205),mix(cuff.y,w.y,.205));
    limbSegment(c,base,cuff,38,19.5*k,p.sleeve,outline,p.jacketLight);
    limbSegment(c,cuff,w,15.4*k,6.9*k,p.skin,outline,p.lit);
    limbSegment(c,cuff,cuffEnd,19.2*k,16*k,p.cuff,outline,p.jacketLight);
    const dx=cuffEnd.x-cuff.x,dy=cuffEnd.y-cuff.y, dd=Math.max(1,Math.hypot(dx,dy));
    const at=point(mix(cuff.x,cuffEnd.x,.66),mix(cuff.y,cuffEnd.y,.66));
    line(c,at.x-dy/dd*12*k,at.y+dx/dd*12*k,at.x+dy/dd*12*k,at.y-dx/dd*12*k,p.seam,1.5);
  }
  function palmLayer(c,p,a,w,k,dir,front){
    c.save();c.translate(w.x,w.y);c.scale(dir*k,k);hand(c,p,{...a,wrist:point(0,0)},front);c.restore();
  }
  function restingPalm(c,p,w,k,dir){
    c.save();c.translate(w.x,w.y);c.scale(dir*k,k);
    shape(c,"M-3 -6 Q4 -9 12 -7 Q19 -6 27 -4 L35 -2 Q38 0 35 2 L25 1 L32 3 Q36 5 32 6 L23 4 L28 7 Q30 9 26 9 L17 6 L21 9 Q22 11 18 10 L9 7 L2 6 L-3 5Z",p.skin,outline,1.65);
    shape(c,"M-1 -4 Q6 -6 13 -4 L22 -2 Q18 -1 13 -2 L5 -2Z",p.lit);
    shape(c,"M7 5 Q13 3 17 2 L22 3 M20 -4 L27 -2",null,p.deep,1.05);
    line(c,31,-1.4,34.2,-.8,p.lit,1.3);c.restore();
  }
  function paintEyeLevel(c,f,s,amount,clock,still,view,partnerLook,partnerExpression){
    const v=eyeLevel(s.active?(s.rightGives?"repayment":"investment"):"idle",s.t,amount,view);
    const own=people[v.flip?1:0], otherRole=v.flip?0:1, otherIsTrustee=!v.flip;
    const other=cast[otherRole][partnerLook] || people[otherRole];
    const near=seatPose(s,v.near,clock,still),far=seatPose(s,v.far,clock+.41,still);
    const farFree=point(426,202+far.breathe*.35);
    const nearFree=point(653,309+near.breathe*.57);
    local(c,v.flip,()=>{
      chest(c,other,far,otherIsTrustee);portrait(c,other,far,otherIsTrustee,partnerExpression);
      perspectiveTable(c,f);
      ellipse(c,farFree.x+13,farFree.y+6,22,3.6,"rgba(61,41,33,.21)",.04);
      ellipse(c,nearFree.x-19,nearFree.y+9,33,5.6,"rgba(61,41,33,.20)",-.06);
      ellipse(c,v.far.palm.x+4,v.far.palm.y+14,22,3.8,"rgba(61,41,33,.12)",-.04);
      ellipse(c,v.near.palm.x-4,v.near.palm.y+19,28,4.8,"rgba(61,41,33,.13)",.06);
      nestPurse(c,farPurse,.80,other,otherIsTrustee);
      oppositeArm(c,other,far,farFree,true);
      restingPalm(c,other,farFree,.91,1);
      oppositeArm(c,other,far,v.far.w,false);
      palmLayer(c,other,far,v.far.w,v.far.k,-1,false);
      nestPurse(c,nearPurse,1.20,own,v.flip);
      firstPersonArm(c,own,nearFree,1.40,true);
      restingPalm(c,own,nearFree,1.55,-1);
      firstPersonArm(c,own,v.near.w,v.near.k,false);palmLayer(c,own,near,v.near.w,v.near.k,1,false);
    });
    // Draw the denomination outside the reflected coordinate system so it reads from either seat.
    const actual=mirror(v.coin,v.flip),k=handScale(actual.y);
    c.save();c.translate(actual.x,actual.y);c.scale(k,k);money(c,{...s,coin:point(0,0)},amount);c.restore();
    local(c,v.flip,()=>{
      palmLayer(c,other,far,v.far.w,v.far.k,-1,true);
      palmLayer(c,own,near,v.near.w,v.near.k,1,true);
    });
  }
  function local(c,right,fn){ c.save();if(right){c.translate(W,0);c.scale(-1,1);}fn();c.restore(); }
  function draw(canvas, options = {}) {
    if(!canvas || !canvas.getContext)return;
    canvasViews.set(canvas,options.view);
    const f=framing(canvas), dpr=clamp(window.devicePixelRatio || 1,1,3);
    const bw=Math.max(1,Math.round(f.w*dpr)),bh=Math.max(1,Math.round(f.h*dpr));
    if(canvas.width!==bw)canvas.width=bw;if(canvas.height!==bh)canvas.height=bh;
    const c=canvas.getContext("2d");
    if(!c)return;
    const s=sequence(options.phase, options.progress, Number.isFinite(options.amount) ? options.amount : 1);
    const amount=Number.isFinite(options.amount)?options.amount:1;
    const clock=Number.isFinite(options.clock)?options.clock:0;
    const poses=[pose(s,false,clock,options.reducedMotion),pose(s,true,clock,options.reducedMotion)];
    c.setTransform(1,0,0,1,0,0);c.clearRect(0,0,canvas.width,canvas.height);
    c.setTransform(bw/f.w*f.scale,0,0,bh/f.h*f.scale,bw/f.w*f.x,bh/f.h*f.y);
    c.lineCap="round";c.lineJoin="round";
    if(options.view==="investor" || options.view==="trustee"){
      paintEyeLevel(c,f,s,amount,clock,options.reducedMotion,options.view,options.partnerLook,options.partnerExpression);
      c.setTransform(1,0,0,1,0,0);
      return;
    }
    poses.forEach((a,i)=>local(c,a.right,()=>{jacket(c,people[i],a);head(c,people[i],a);}));
    table(c,f);
    poses.forEach((a,i)=>local(c,a.right,()=>pouch(c,people[i],a.right)));
    poses.forEach((a,i)=>local(c,a.right,()=>{arm(c,people[i],a);hand(c,people[i],a,false);}));
    money(c,s,amount);
    poses.forEach((a,i)=>local(c,a.right,()=>hand(c,people[i],a,true)));
    c.setTransform(1,0,0,1,0,0);
  }
  window.MarketCharacters = Object.freeze({ draw, anchors, toScreen });
})();
