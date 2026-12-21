const assert = require("node:assert/strict");
const {series,segments,plot,outcomeSummary}=require("./web/research.js");
const run={points:[
    {at:"2026-12-21T01:00:00Z",metrics:{total_timesteps:256,ep_rew_mean:-325,entropy_loss:-2.1}},
    {at:"2026-12-21T01:01:00Z",metrics:{total_timesteps:512,ep_rew_mean:null}},
    {at:"2026-12-21T01:02:00Z",metrics:{total_timesteps:768,ep_rew_mean:-334,entropy_loss:-1.5}}
],outcomes:[{source:"structured",kind:"descent",depth:2},{source:"legacy",kind:"floor_marker",depth:2}]};
assert.equal(series(run,"entropy_loss","steps")[0].y,2.1);
assert.equal(segments(series(run,"ep_rew_mean","steps")).length,2);
assert.equal(series(run,"ep_rew_mean","time")[0].x,Date.parse(run.points[0].at));
assert.equal(outcomeSummary(run)[1],1);
assert.equal(outcomeSummary(run)[7],1);
assert.equal(outcomeSummary({outcomes:[{source:"legacy",kind:"floor_marker",depth:2}]})[1],null);
const html=plot("ep_rew_mean","Mean reward","Return","Note",{yuri:run,triad:null},"steps");
assert.match(html,/n=2/);
assert.doesNotMatch(html,/NaN|Infinity/);
assert.match(plot("fps","FPS","steps/s","",{yuri:run,triad:run},"steps"),/No valid samples/);
const many=Array.from({length:10000},(_,i)=>({x:i,y:i===6000?-999:2}));
assert.ok(segments(many)[0].some(p=>p.y===-999));
assert.ok(segments(many)[0].length<710);
console.log("Research chart tests passed");
