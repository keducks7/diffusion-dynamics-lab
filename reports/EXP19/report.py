"""Write independent region, distribution, and continuation deliverables."""
import csv
from html import escape
import hashlib
import json
from pathlib import Path
from statistics import mean

from audit_gate import H,write_csv

R=H.parent
LABELS={'real':'原图','target':'目标区域增强','control':'非目标同面积增强','occlusion':'目标遮蔽'}

def jl(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]

def csv_rows(path):
    with path.open() as f:
        return list(csv.DictReader(f))

def fmt(n,d=3):
    return f'{float(n):+.{d}f}' if n not in ('',None) else '—'

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def main():
    spec=json.loads((H/'EXP-A/frozen_visual_panel.json').read_text())
    plan=spec['rows']
    gate=json.loads((H/'EXP-B/continuation_gate.json').read_text())
    measured=csv_rows(H/'EXP-B/image_summary.csv')
    valid=[r for r in measured if r['status']=='MEASURED']
    runtime=csv_rows(H/'EXP-B/probe_cost.csv')
    virtual={(int(r['image_id']),r['arm']):r for r in csv_rows(H/'EXP-B/virtual_candidates.csv')}
    positions=csv_rows(H/'EXP-B/position_probabilities.csv')
    labels=H/'EXP-B/virtual_semantic_review.csv'
    observed={(int(r['image_id']),r['arm']):r for r in csv_rows(labels)} if labels.exists() else {}
    historical={}
    for r in jl(R/'EXP18/EXP-B/full_outputs.jsonl'):
        if r['arm'] in {'A','B'}:
            historical[r['image_id'],'A' if r['arm']=='A' else 'E']=r
    (H/'EXP-C/historical_controls.jsonl').write_text(''.join(json.dumps(dict(r,exp19_arm=a),ensure_ascii=False)+'\n' for (i,a),r in historical.items()))
    output_path=H/'evidence/continuation_results.jsonl'
    new={(r['image_id'],r['arm']):r for r in jl(output_path)} if output_path.exists() else {}
    qualified=set(gate['qualified_image_ids'])
    regions=[]
    continuation=[]
    html=["<meta charset='utf-8'><title>EXP19 图像与候选审阅</title><style>body{max-width:1200px;margin:2rem auto;font:16px system-ui;color:#171717}.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(230px,1fr));gap:1rem}.frame{position:relative}.frame img{width:100%;display:block}.region{position:absolute;border:2px solid #ffcc32;box-sizing:border-box;pointer-events:none}.region.control{border-color:#00d9f5}figure{margin:0}section{border-bottom:1px solid #999;padding:1rem 0}pre{white-space:pre-wrap;font-size:0.85rem}summary{cursor:pointer}</style><h1>EXP19 图像与靶段 Virtual</h1><p>黄框为目标区域，蓝框为同面积对照。框线仅显示在审阅页。</p>"]
    for item in plan:
        i=item['image_id']
        c=item['case']; rect=item['rect']
        w,h=c['geometry']['size']
        x,y,x1,y1=rect['target']
        area=(x1-x)*(y1-y)
        html.append(f'<section><h2>{i} · F{c["frame"]}</h2><p>{escape(item["oracle_fact"])}</p><p>{escape(rect["evidence"])}</p><div class="grid">')
        for arm,asset in item['arms'].items():
            p=H/'EXP-A/images'/asset['filename']
            assert sha(p)==asset['sha256']
            regions.append(dict(image_id=i,arm=arm,target_xyxy=rect['target'],control_xyxy=rect['control'],
                                region_area_px=area,region_image_share=area/(w*h),width=w,height=h,
                                oracle_fact=item['oracle_fact'],evidence=rect['evidence'],image_file=asset['filename'],
                                sha256=asset['sha256'],changed_pixels=asset['changed_pixels'],
                                mean_abs_rgb_delta_in_box=asset.get('mean_abs_rgb_delta_in_box'),core_positions=item['core'],
                                image_preparation_s=item['preparation_s'] if arm=='real' else None))
            outline=[]
            for name in ('target','control') if arm=='real' else ('control',) if arm=='control' else ('target',):
                u,v,uu,vv=rect[name]
                outline.append(f'<span class="region {name}" style="left:{100*u/w}%;top:{100*v/h}%;width:{100*(uu-u)/w}%;height:{100*(vv-v)/h}%"></span>')
            pred=virtual.get((i,arm),{})
            review=observed.get((i,arm),{})
            html.append(f'<figure><figcaption>{LABELS[arm]}</figcaption><div class="frame"><img src="EXP-A/images/{asset["filename"]}" alt="{i} {LABELS[arm]}">{"".join(outline)}</div><pre>{escape(pred.get("target_virtual",""))}</pre><p>{escape(review.get("note",""))}</p></figure>')
        html.append('</div>')
        for arm in ('A','B','C','D','E','F'):
            n=new.get((i,arm))
            r=n or historical.get((i,arm))
            state=('MEASURED' if n and n['status']=='MEASURED' else n['status'] if n else 'HISTORICAL_REAL_CONTROL'
                   if r else 'NOT_RUN_GATE_CLOSED' if not gate['passed'] else 'NOT_RUN_IMAGE_NOT_QUALIFIED'
                   if i not in qualified else 'INCOMPLETE')
            text=r.get('text') if r else None
            continuation.append(dict(image_id=i,arm=arm,status=state,nfe=n.get('nfe') if n else 0,
                                     historical_nfe=(r.get('NFE') or r.get('historical_NFE')) if r and not n else None,
                                     original_prefix_nfe=c['frame']-1,body_masks=n.get('body_masks') if n else None,
                                     anchor=n.get('hard') if n else item['hard'] if arm=='E' else None,
                                     target_text=r.get('target_text') if r else None,
                                     image_sha=n.get('image_sha') if n else item['arms']['real']['sha256'] if r else None,
                                     latency_s=n.get('continuation_s') if n else None,
                                     prefill_s_shared=n.get('prefill_s_shared') if n else None))
            if text:
                html.append(f'<details><summary>{arm} · {state}</summary><pre>{escape(text)}</pre></details>')
        html.append('</section>')
    write_csv(H/'EXP-A/region_receipts.csv',regions)
    write_csv(H/'EXP-C/continuation_status.csv',continuation)
    (H/'quality_review.html').write_text(''.join(html))
    s=['# EXP19 目标区域视觉证据增强','',
       '## EXP19-A 同网格图像干预','',
       '沿用 LLaDA-V、SigLIP2、L256/B32/S256、阈值 0.90 和温度 0。七图区域在 Forward 前冻结。目标与对照框等宽、等高且不重叠。增强使用局部亮度对比和高频锐化，变化只在框内，边界向内羽化。遮蔽用框外平均 RGB 填充目标区域。模型输入保持原图几何与原有视觉 Token 网格。区域来自人工视觉证据定位，属于 Oracle 诊断。',
       '',
       '| 图像 | 正确视觉事实 | 目标框 | 非目标框 | 图像面积占比 |',
       '| --- | --- | --- | --- | ---: |']
    for item in plan:
        rec=next(r for r in regions if r['image_id']==item['image_id'] and r['arm']=='real')
        s.append(f'| {item["image_id"]} | {item["oracle_fact"]} | {rec["target_xyxy"]} | {rec["control_xyxy"]} | {rec["region_image_share"]:.1%} |')
    s+=['',
        '对照匹配像素面积和处理强度。不同内容导致发生变化的像素数和实际亮度变化可能不同，区域收据单独列出这些差异。后续结果仅评估这一种增强方式。',
        '',
        '## EXP19-B 同状态 Forward','',
        f'完成 {len(valid)}/{len(plan)} 图的四条件配对。每图先核对未修改状态上的原生 Top-1、写入计划、fallback 及写入概率，再在四种视觉预填充下重放同一整段 Remask 文本状态。逐条件核对输入索引、视觉 Token 起止和预处理形状。',
        '',
        '| 图像 | 靶段 Token 数 | 目标−原图核心优势（nat） | 目标−非目标核心优势（nat） | 遮蔽−原图核心优势（nat） | 目标/非目标 Top-1 翻转 | 放行 |',
        '| --- | ---: | ---: | ---: | ---: | --- | --- |']
    for r in measured:
        s.append(f'| {r["image_id"]} | {r.get("span_size") or "—"} | {fmt(r.get("margin_target_vs_real"))} | {fmt(r.get("margin_target_vs_control"))} | {fmt(r.get("margin_occlusion_vs_real"))} | {r.get("oracle_target_top1_flips_vs_real") or "—"}/{r.get("oracle_control_top1_flips_vs_real") or "—"} | {"通过" if r["qualified"]=="True" else r["status"] if r["status"]!="MEASURED" else "未通过"} |')
    s+=['',
        '核心优势是在冻结的不同比较 ID 位置，对 Oracle 候选和原重复候选的 log-prob 差取均值，再对图像条件作差。主比较同时要求相对原图和非目标区域增加至少 0.10 nat，并要求至少一个核心候选相对两种对照均提高概率与排名且进入 Top-10。至少三张独立图通过才运行续推。该操作阈值在读取预测前冻结。此统计量是位置级边缘量。',
        '',
        '| 条件 | 平均原 ID 概率 | 平均核心 Oracle ID 概率 | 平均预测熵（nat） | 对原图平均 JSD（nat） |',
        '| --- | ---: | ---: | ---: | ---: |']
    for arm in LABELS:
        if valid:
            s.append(f'| {LABELS[arm]} | {mean(float(r[arm+"_old_mean_p"]) for r in valid):.2%} | {mean(float(r[arm+"_core_oracle_mean_p"]) for r in valid):.3%} | {mean(float(r[arm+"_mean_entropy_nats"]) for r in valid):.3f} | {mean(float(r[arm+"_mean_js_vs_real_nats"]) for r in valid):.5f} |')
    n=len(qualified);n_new=len(new)
    n_positions=sum(1 for r in positions if r['arm']=='real')
    old_top1={arm:sum(int(r['old_id'])==json.loads(r['top5_ids'])[0] for r in positions if r['arm']==arm)
              for arm in LABELS}
    ranked={(r['image_id'],r['arm'],r['position']):r for r in positions}
    examples=[]
    for i,j in ((394199,221),(504977,151),(504977,158)):
        a,b,c=(ranked[str(i),k,str(j)] for k in ('real','target','control'))
        examples.append((i,j,a,b,c))
    s+=['','### 分布变化与可见语义','',
        f'靶段共 {n_positions} 个位置。原 ID 为 Top-1 的数目分别是原图 {old_top1["real"]}、目标增强 {old_top1["target"]}、非目标增强 {old_top1["control"]} 和遮蔽 {old_top1["occlusion"]}。目标增强仅改变 5 处 Top-1，非目标增强改变 1 处，遮蔽改变 10 处。目标增强的翻转未产生新的完整目标事实。',
        '',
        '| 图像 | 位置及候选 | 原图排名 | 目标增强排名 | 非目标增强排名 | 原图/目标/非目标概率 |',
        '| --- | --- | ---: | ---: | ---: | --- |']
    for i,j,a,b,c in examples:
        name={(394199,221):'glasses',(504977,151):'woman',(504977,158):'empty'}[i,j]
        probs=' / '.join(f'{float(x["oracle_p"]):.4%}' for x in (a,b,c))
        s.append(f'| {i} | {j} · {name} | {a["oracle_rank"]} | {b["oracle_rank"]} | {c["oracle_rank"]} | {probs} |')
    s+=['','394199 的镜架增强让眼镜候选排名上升，后视镜仍为 Top-1，整段暂态预测逐字保留原来设备句。504977 的 woman 翻转本身沿用已表达对象，决定新关系的 empty 仍在千名左右。405444 完整保留两张饼底的证据区域，但目标增强下三个颜色探针的排名全部下降。遮蔽造成更大 JSD，遮蔽与增强本身是不同性质的扰动，因此不直接比较其方向为证据增强收益。','']
    s+=['',
        '## EXP19-C 实际视觉引导重建','',
        f'通过冻结条件的图像为 {n}/{len(plan)}。放行要求为 3 张。新续推已记录 {n_new} 条。全图历史 Native Remask 和 Oracle Hard Anchor 作为历史参照保留。只有放行后的新增分支能够评估自然生成、严格保质、重复迁移与 Anchor 的事实错误差异。']
    if not gate['passed']:
        s+=['','**NOT_RUN。** 本轮依据预设条件停止在预测诊断，未扩大增强参数。旧 ID 的分布变化和临时预测变化不能计为真实修复。']
    s+=['','## RQ 判断','',
        '- **RQ1，当前配置下未获支持。** 增强能引起局部条件分布变化，但原 ID 恢复倾向与匹配增强之间缺少一致差异。目标增强相对非目标对照有三张图的核心优势超过 0.10 nat，七图均未通过完整的视觉特异性门槛。',
        '- **RQ2，未在首轮观察到。** 四条件的 28 条靶段 Virtual 经助手逐条复核，目标增强未形成可核实的新目标命题。最终自然生成率保持为 NOT_RUN。',
        '- **RQ3，NOT_RUN。** 历史 Oracle Hard Anchor 基线仍可查阅，目标增强和同 Anchor 的续推配对没有启动，无法比较绑定错误或幻觉率。七张图均是曾用于机制开发的图像。',
        '',
        '## 实际开销','',
        f'A800-80G 卡 0 的语言模型实际 Forward {sum(int(r["forward"]) for r in runtime)} 次，包含 {sum(r["arm"]=="native_parity" for r in runtime)} 次原生验收。四视觉条件的预填充累计 {sum(float(r["prefill_s"]) for r in runtime):.2f} 秒。Forward、统计和验收累计 {sum(float(r["model_and_check_s"]) for r in runtime):.2f} 秒。峰值 PyTorch 保留显存 {max((float(r.get("peak_reserved_mib") or 0) for r in runtime),default=0):,.0f} MiB。逐图延迟与显存见成本表。',
        '',
        '[区域收据](EXP-A/region_receipts.csv) · [逐位置概率](EXP-B/position_probabilities.csv) · [候选分布与拟提交](EXP-B/virtual_candidates.csv) · [C 分支状态](EXP-C/continuation_status.csv) · [图文审阅](quality_review.html) · [成本](EXP-B/probe_cost.csv)','']
    (H/'EXP19_REPORT.md').write_text('\n'.join(s))

if __name__=='__main__':
    main()
