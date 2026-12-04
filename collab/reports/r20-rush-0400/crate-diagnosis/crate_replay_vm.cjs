const fs = require('node:fs');
const vm = require('node:vm');
const { URLSearchParams } = require('node:url');
const { events, checkpoints } = JSON.parse(fs.readFileSync(0, 'utf-8'));
const html = fs.readFileSync(process.argv[2], 'utf-8');
const window = {}, handlers = {}, canvas = { width:800, height:800 };
window.addEventListener = (name, cb) => { handlers[name] = cb; };
canvas.addEventListener = (name, cb) => { handlers[name] = cb; };
canvas.getContext = () => ({});
canvas.getBoundingClientRect = () => ({ left:0, top:0, width:800, height:800 });
const code = html.match(/<script>([\s\S]+?)<\/script>/)[1].replace(
  '  window.__GGA_BENCH__ = {', 
  `  window.state = () => ({phase, score, best, x:px, y:py, level:levelIndex, steps,
     floor:floor.map(row=>row.slice()), boxes:boxes.map(({x,y})=>[x,y])});
  window.__GGA_BENCH__ = {`);
vm.runInNewContext(code, { window, URLSearchParams, location:{search:'?seed=42'},
  document:{getElementById:()=>canvas}, requestAnimationFrame:()=>{} });
const dirs = {ArrowUp:[0,-1],ArrowDown:[0,1],ArrowLeft:[-1,0],ArrowRight:[1,0],
  KeyW:[0,-1],KeyS:[0,1],KeyA:[-1,0],KeyD:[1,0]};
function label(event, pre, post) {
  if (pre.phase !== post.phase) return 'phase_changed';
  if (pre.level !== post.level) return 'level_changed';
  if (pre.x !== post.x || pre.y !== post.y) return 'hero_moved';
  if (pre.score !== post.score || pre.steps !== post.steps) return 'other_state_change';
  const dir = event.kind === 'key' && dirs[event.code];
  if (pre.phase === 'playing' && dir) {
    const x=pre.x+dir[0], y=pre.y+dir[1];
    if (!pre.floor[y] || !pre.floor[y][x] || pre.floor[y][x]==='#') return 'wall';
    if (pre.boxes.some(([bx,by])=>bx===x && by===y)) return 'blocked_box';
  }
  return 'unchanged';
}
const rows=[], checkpoint_mismatches=[];
let index=0;
for (const c of checkpoints) {
  // The archived picture is pre-input at the sampled frame.
  while (index < events.length && events[index].frame < c.frame) {
    const event=events[index++], pre=window.state();
    if (event.kind==='key') handlers.keydown({code:event.code, repeat:false, preventDefault(){}});
    else handlers.pointerdown({clientX:event.x,clientY:event.y});
    const post=window.state();
    rows.push({...event,effect:label(event,pre,post), before:{hero:[pre.x,pre.y],level:pre.level,steps:pre.steps},
      after:{hero:[post.x,post.y],level:post.level,steps:post.steps}});
  }
  const state=window.state();
  if (c.phase!==state.phase || c.score!==state.score || c.best_score!==state.best) {
    checkpoint_mismatches.push({frame:c.frame,expected:[c.phase,c.score,c.best_score],actual:[state.phase,state.score,state.best]});
  }
}
console.log(JSON.stringify({checkpoint_count:checkpoints.length,checkpoint_mismatches,rows}));
