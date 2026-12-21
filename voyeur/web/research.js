/* Run-scoped research view. No external assets or network requests. */
(function (root) {
    "use strict";
    const bots = ["yuri", "triad"];
    const names = {yuri: "Yuri-a-matic", triad: "Lily’s Triad"};
    const metrics = [
        ["ep_rew_mean", "Mean episode reward", "Return", "Compare only matching reward configurations."],
        ["ep_len_mean", "Mean episode length", "Steps", "Longer episodes do not necessarily imply progression."],
        ["explained_variance", "Explained variance", "Variance explained", "Near zero indicates weak value prediction."],
        ["entropy_loss", "Policy entropy", "Entropy", "Negative entropy loss, shown as positive entropy."],
        ["fps", "Training throughput", "Steps/s", "Reported PPO FPS; may be rounded."],
        ["approx_kl", "Approximate KL", "KL", "Policy change per update; not a gameplay score."]
    ];
    const escape = v => String(v ?? "").replace(/[&<>"']/g, c => ({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"}[c]));
    const number = v => !Number.isFinite(v) ? "—" :
        Math.abs(v) > 0 && Math.abs(v) < 0.001 ? v.toExponential(2) :
        v.toLocaleString(undefined, {maximumSignificantDigits: 5});
    const date = v => v && Number.isFinite(Date.parse(v)) ? new Date(v).toLocaleString() : "—";
    let snapshot = null, status = "Waiting for research history…", busy = false, axis = "steps";
    const choices = {yuri: "", triad: ""};
    const runs = b => Array.isArray(snapshot?.bots?.[b]?.runs) ? snapshot.bots[b].runs : [];
    function chosen(b) {
        if (choices[b] === "off") return null;
        const info=snapshot?.bots?.[b];
        return runs(b).find(r => r.id === choices[b]) ||
            runs(b).filter(r=>r.container_id===info?.current_container&&r.container_started===info?.current_started).at(-1) ||
            runs(b).at(-1) || null;
    }

    function series(run, metric, xAxis) {
        return (run?.points || []).map(p => {
            const x = xAxis === "time" ? Date.parse(p.at) : p.metrics?.total_timesteps;
            const v = p.metrics?.[metric];
            return {x, y: Number.isFinite(v) ? (metric === "entropy_loss" ? -v : v) : null};
        }).filter(p => Number.isFinite(p.x));
    }
    // Preserve local extrema when rendering long histories; nulls break paths.
    function reduceSegment(points, limit = 700) {
        if (points.length <= limit) return points;
        const out = [], stride = Math.ceil(points.length / (limit / 4));
        for (let i = 0; i < points.length; i += stride) {
            const block = points.slice(i, i + stride);
            let lo = 0, hi = 0;
            for (let j = 1; j < block.length; ++j) {
                if (block[j].y < block[lo].y) lo = j;
                if (block[j].y > block[hi].y) hi = j;
            }
            for (const j of [...new Set([0, lo, hi, block.length - 1])].sort((a,b) => a-b)) out.push(block[j]);
        }
        return out;
    }
    function segments(points) {
        const groups = [];
        let current = [];
        for (const p of points) {
            if (p.y === null) {
                if (current.length) groups.push(reduceSegment(current));
                current = [];
            } else current.push(p);
        }
        if (current.length) groups.push(reduceSegment(current));
        return groups;
    }
    function extent(values) {
        let low = Infinity, high = -Infinity;
        for (const v of values) if (Number.isFinite(v)) { low = Math.min(low, v); high = Math.max(high, v); }
        return [low, high];
    }
    function plot(metric, title, unit, note, selected, xAxis) {
        const rows = bots.map(b => ({b, points: series(selected[b], metric, xAxis)}));
        const visible = rows.flatMap(s => s.points.filter(p => p.y !== null));
        const summary = rows.map(s => {
            const valid = s.points.filter(p => p.y !== null);
            const last = valid.at(-1);
            return `<span class="research-key ${s.b}"><i aria-hidden="true"></i>${names[s.b]} <strong>${number(last?.y)}</strong> <small>(n=${valid.length})</small></span>`;
        }).join("");
        if (!visible.length) return `<section class="research-chart"><h3>${title}</h3><p class="research-empty">No valid samples in the selected history.</p></section>`;
        const W = 530, H = 230, L = 72, R = W-18, T = 14, B = H-42;
        let [xmin,xmax] = extent(visible.map(p => p.x));
        let [ymin,ymax] = extent(visible.map(p => p.y));
        if (metric === "explained_variance") { ymin = Math.min(0,ymin); ymax = Math.max(0,ymax); }
        if (xmin === xmax) { const pad = xAxis === "time" ? 60000 : 1; xmin -= pad; xmax += pad; }
        if (ymin === ymax) { const pad = Math.max(Math.abs(ymin)*.04, 0.00001); ymin -= pad; ymax += pad; }
        const xx = v => L + (v-xmin)/(xmax-xmin)*(R-L);
        const yy = v => B - (v-ymin)/(ymax-ymin)*(B-T);
        const label = x => xAxis === "time" ? new Date(x).toLocaleString(undefined,{month:"short",day:"numeric",hour:"2-digit",minute:"2-digit"}) : number(x);
        let svg = "";
        for (let i=0;i<=4;i++) {
            const y = ymin + (ymax-ymin)*i/4, py = yy(y);
            svg += `<line class="plot-grid" x1="${L}" y1="${py}" x2="${R}" y2="${py}"/><text x="${L-8}" y="${py+4}" text-anchor="end">${escape(number(y))}</text>`;
        }
        for (let i=0;i<=2;i++) {
            const x = xmin + (xmax-xmin)*i/2, px = xx(x);
            svg += `<text x="${px}" y="${B+18}" text-anchor="${i===0?"start":i===2?"end":"middle"}">${escape(label(x))}</text>`;
        }
        if (ymin < 0 && ymax > 0) svg += `<line class="plot-zero" x1="${L}" y1="${yy(0)}" x2="${R}" y2="${yy(0)}"/>`;
        for (const row of rows) for (const group of segments(row.points)) {
            const d = group.map((p,i) => `${i?"L":"M"}${xx(p.x).toFixed(2)},${yy(p.y).toFixed(2)}`).join(" ");
            svg += `<path class="plot-line ${row.b}" d="${d}"/>`;
            if (group.length === 1) svg += `<circle class="plot-point ${row.b}" cx="${xx(group[0].x)}" cy="${yy(group[0].y)}" r="3"/>`;
        }
        return `<section class="research-chart"><h3>${title}</h3><div class="research-chart-legend">${summary}</div><svg class="research-plot" viewBox="0 0 ${W} ${H}" role="img" aria-label="${escape(title)} by ${xAxis==="time"?"wall time":"training steps"}; ${escape(unit)}">${svg}<text x="${(L+R)/2}" y="${H-5}" text-anchor="middle">${xAxis==="time"?"Local wall time":"Total training steps"}</text></svg><small>${note}</small></section>`;
    }
    function outcomeSummary(run) {
        if (!run) return null;
        const all = run.outcomes || [], structured = all.filter(e=>e.source==="structured");
        const legacy = all.filter(e=>e.source==="legacy");
        const count = (rows,k) => rows.filter(e=>e.kind===k).length;
        const depths = all.map(e=>e.depth).filter(v=>Number.isFinite(v)&&v>0);
        const deathDepths = structured.filter(e=>e.kind==="death"&&Number.isFinite(e.depth)&&e.depth>0).map(e=>e.depth);
        return [
            depths.length ? extent(depths)[1] : null,
            structured.length ? count(structured,"descent") : null,
            structured.length ? count(structured,"death") : null,
            deathDepths.length ? deathDepths.reduce((a,b)=>a+b,0)/deathDepths.length : null,
            structured.length ? count(structured,"terminal_unknown") : null,
            structured.length ? count(structured,"truncated") : null,
            structured.length ? count(structured,"victory") : null,
            legacy.length ? count(legacy,"floor_marker") : null,
            legacy.length ? count(legacy,"terminal_unknown") : null,
            legacy.length ? count(legacy,"stair_timeout") : null
        ];
    }
    function outcomeTable(selected) {
        const rows = ["Deepest observed floor","Structured descents","Confirmed deaths","Mean confirmed death depth","Structured unconfirmed endings","Structured truncations","Structured victories","Legacy floor markers","Legacy inferred endings","Legacy stair-search timeouts"];
        const values = bots.map(b=>outcomeSummary(selected[b]));
        return `<section class="research-outcomes"><h3>Gameplay outcomes in selected history</h3><div class="research-scroll"><table><thead><tr><th scope="col">Metric</th><th scope="col">Yuri</th><th scope="col">Triad</th></tr></thead><tbody>${rows.map((r,i)=>`<tr><th scope="row">${r}</th>${values.map(v=>`<td>${number(v?.[i])}</td>`).join("")}</tr>`).join("")}</tbody></table></div><p><small>Legacy and structured events can describe the same occurrence. Do not add their counts. A dash means no relevant evidence; zero means no matching event in the observed source, not a lifetime result.</small></p></section>`;
    }
    function controls(host) {
        host.innerHTML = `<section class="research-toolbar"><h2>Research</h2><p>Historical PPO tables and gameplay outcomes. Watch remains the live surveillance view.</p><div class="research-controls"><label>Yuri run <select id="research-yuri"></select></label><label>Triad run <select id="research-triad"></select></label><label>Horizontal axis <select id="research-axis"><option value="steps">Training steps</option><option value="time">Wall time</option></select></label><button id="research-export" type="button">Export selected metrics (CSV)</button></div><p class="research-status" id="research-status" role="status"></p><div id="research-coverage" class="research-coverage"></div></section><div id="research-results"></div>`;
        for (const b of bots) host.querySelector("#research-"+b).addEventListener("change", e=>{choices[b]=e.target.value; update(host);});
        const select = host.querySelector("#research-axis");
        select.value=axis; select.addEventListener("change",e=>{axis=e.target.value;update(host);});
        host.querySelector("#research-export").addEventListener("click",exportCsv);
    }
    function update(host) {
        if (!host.querySelector("#research-results")) controls(host);
        const selected = Object.fromEntries(bots.map(b=>[b,chosen(b)]));
        const coverage = [];
        for (const b of bots) {
            const select = host.querySelector("#research-"+b);
            const options = '<option value="">Latest available run</option><option value="off">Hide this system</option>'+runs(b).map(r=>`<option value="${escape(r.id)}">${escape(date(r.first_at))} · ${escape(String(r.container_id).slice(0,12))} · ${(r.points||[]).length} tables</option>`).join("");
            if (select.dataset.options !== options) {select.innerHTML=options;select.dataset.options=options;}
            select.value=choices[b];
            const r = selected[b], info = snapshot?.bots?.[b];
            if (r) coverage.push(`<div><strong class="${b}">${names[b]}</strong> · ${(r.points||[]).length} PPO tables · ${(r.outcomes||[]).length} event records<br><small>${escape(date(r.first_at))} – ${escape(date(r.last_at))} · Container ${escape(String(r.container_id).slice(0,12))}${info?.registered&&r.container_id===info.current_container&&r.container_started===info.current_started&&r===runs(b).at(-1)?" · Current container session":" · Archived/earlier session"}${info?.error?" · Collector error: "+escape(info.error):""}</small></div>`);
            else if (choices[b]!=="off") coverage.push(`<div><strong class="${b}">${names[b]}</strong> · ${info?.error?escape(info.error):"Waiting for retained logs"}</div>`);
        }
        host.querySelector("#research-status").textContent=status;
        host.querySelector("#research-coverage").innerHTML=coverage.join("");
        host.querySelector("#research-export").disabled=!bots.some(b=>selected[b]?.points?.length);
        host.querySelector("#research-results").innerHTML=bots.some(b=>selected[b])?
            `<div class="research-grid">${metrics.map(m=>plot(...m,selected,axis)).join("")}</div>${outcomeTable(selected)}`:
            '<section class="research-empty"><h3>No research data selected</h3><p>Choose a system with retained logs. Valid PPO tables appear after the collector imports history.</p></section>';
    }
    function exportCsv() {
        const keys=["total_timesteps","n_updates","ep_rew_mean","ep_len_mean","explained_variance","entropy_loss","fps","approx_kl","value_loss","policy_gradient_loss","loss","clip_fraction","clip_range","learning_rate","time_elapsed"];
        const quote = v => '"'+String(v??"").replaceAll('"','""')+'"';
        const lines=[["bot","run_id","timestamp",...keys].map(quote).join(",")];
        for (const b of bots) {const r=chosen(b); for (const p of r?.points||[]) lines.push([b,r.id,p.at,...keys.map(k=>p.metrics?.[k])].map(quote).join(","));}
        const url=URL.createObjectURL(new Blob([lines.join("\n")+"\n"],{type:"text/csv;charset=utf-8"}));
        const a=document.createElement("a");a.href=url;a.download="voyeur-research.csv";a.click();setTimeout(()=>URL.revokeObjectURL(url),1000);
    }
    async function refresh(host) {
        if (busy) return;
        busy=true;
        try {
            const response=await fetch("research.json",{cache:"no-store"});
            if(!response.ok) throw Error("History endpoint unavailable");
            const result=await response.json();
            if(result.version!==5||!result.bots||!Number.isFinite(result.generated_at)) throw Error("Unsupported history version");
            snapshot=result;
            const stale = Date.now()/1000-result.generated_at>120;
            status=(stale?"Cached history; collector has not published recently. ":"History updated "+new Date(result.generated_at*1000).toLocaleString()+". ")+"Coverage is limited to retained Docker logs and locally cached samples.";
        } catch (err) {
            status=(snapshot?"Showing cached history. ":"Research history unavailable. ")+err.message+". The v5 collector must be running.";
        } finally {busy=false;if(host.querySelector("#research-results")) update(host);}
    }
    function render(host) {
        if (!host.querySelector("#research-results")) {controls(host);update(host);refresh(host);}
    }
    root.VoyeurResearch={render,refresh};
    if(typeof module!=="undefined") module.exports={series,segments,plot,outcomeSummary};
})(typeof window!=="undefined"?window:globalThis);
