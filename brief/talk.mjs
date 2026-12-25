import fs from 'node:fs'
import {Presentation,PresentationFile} from 'file:///C:/Users/NewAdmin/.cache/codex-runtimes/codex-primary-runtime/dependencies/node/node_modules/@oai/artifact-tool/dist/artifact_tool.mjs'
import {makeSpeakerNotesParagraphs} from 'file:///C:/Users/NewAdmin/.codex/plugins/cache/openai-primary-runtime/presentations/26.1130.10127/skills/presentations/container_tools/artifact_tool_utils.mjs'
const p=Presentation.create({slideSize:{width:1280,height:720}}),d=JSON.parse(fs.readFileSync('brief/stats.json')), navy='#063465',blue='#005EAD',ink='#183650',gray='#45647D',white='#FFFFFF',font='Microsoft YaHei'
let s,num=0,notes=[],clock=0
function txt(name,x,y,w,h,str,size=26,color=ink,bold=false){
const box=s.shapes.add({name,geometry:'textbox',position:{left:x,top:y,width:w,height:h},fill:'none',line:{fill:'none',width:0,style:'solid'}})
box.name=name;box.text=str; box.text.style={typeface:font,fontSize:size,color,bold,wrap:'square',autoFit:'none',verticalAlignment:'middle',insets:{left:0,right:0,top:0,bottom:0}}}
function img(file,x,y,w,h,alt){s.images.add({blob:fs.readFileSync('brief/'+file+'.png'),contentType:'image/png',alt,position:{left:x,top:y,width:w,height:h},fit:'contain'})}
function frame(id,x,y,size,label){img('v'+id,x,y,size,size,label);txt('画面说明'+id,x,y+size+9,size+5,42,label,21,gray,true)}
function slide(title,sub){
s=p.slides.add();num++;s.background.fill=num==1?navy:white
if(num>1){txt('Title',66,38,1150,68,title,44,navy,true);txt('Subtitle',68,116,1150,46,sub,25,gray);txt('页脚',68,652,910,36,'上海交通大学    /    人工智能第二次大作业                                  Minecraft 生存决策',17,gray);txt('页码',1154,652,65,36,String(num).padStart(2,'0'),18,blue,true)}}
function note(sec,body,...sources){
const f=t=>Math.floor(t/60)+':'+String(t%60).padStart(2,'0')
let time=f(clock)+' 至 '+f(clock+sec)+'，'+sec+' 秒';clock+=sec
s.speakerNotes.text=makeSpeakerNotesParagraphs({cues:[time,body],sources})
notes.push([time,body,sources])}
function pair(y,a,b,x=68,w=1100){txt(a,x,y,w,44,a,28,blue,true);txt('说明'+y,x,y+50,w,76,b,24,ink)}
function table(rows,widths,y,h,x=68){
let t=s.tables.add({rows:rows.length,columns:widths.length,left:x,top:y,width:widths.reduce((a,b)=>a+b),height:h,columnWidths:widths,values:rows})
for(let i=0;i<rows.length;i++)for(let j=0;j<widths.length;j++){let c=t.getCell(i,j);c.fill=i==0?navy:i%2?'#EDF4FA':'#F8FAFD';c.text.style={typeface:font,fontSize:24,bold:!i||!j,color:i?ink:white,verticalAlignment:'middle',alignment:'center'}}
}
slide()
img('image2',74,52,272,89,'上海交通大学校标')
txt('Title',72,204,1110,100,'在 Minecraft 里活过一天',68,white,true)
txt('Subtitle',76,322,1160,78,'从模仿学习到强化学习，训练收益能带进整局吗？',37,'#DEEEFF')
txt('课程',78,558,585,64,'人工智能第二次大作业    /    模仿学习与强化学习',24,white)
img('image1',667,465,544,175,'交大校门线稿')
note(20,'我们要让智能体在陌生的出生位置活过一天，还要完成采木、合成、狩猎和采矿。今天我们追一个问题，模仿老师、再用奖励练习，训练时进步了，接回完整游戏还管用吗？','大作业 2 介绍，第 5、6 页','上海交大 2022 新版 PPT 模板，简单蓝，沈小丹')
slide('活过一天，还要在限时内完成技能','一次生存最多 24,000 刻。课程分别考察生存结果、里程碑技能与课堂展示。')
table([['课程任务','截止刻数','我们如何安排动作'],['探索','1,600','离出生点至少 32 格，不能靠绕圈累计'],['采木与放置工作台','2,400 / 3,600','三木达标，有时间再多拿一块做备用镐'],['工具与狩猎','6,000','先做工具，获得肉后提前结束追猎'],['进食与火把','7,200 / 12,000','饥饿时插入进食，采矿到时转入庇护']],[308,245,591],192,336)
txt('结论',68,554,1140,70,'早期庇护另限 2,400 刻。夜里成功封顶，依然可能错过这项得分。',27,blue,true)
note(35,'作业把存活和技能分开看，参考权重各占四成，展示占两成。比如探索看离出生点的距离，来回跑一百格也可能不达标。三块原木就能拿采木目标，我们争取第四块，是为了备用木镐。另一个容易误解的点是庇护。两千四百刻内完成才算早期庇护，白天采完矿再封顶有助于活下来，却补不回早期任务。','upstream/Homework2-Minecraft.md §6','upstream/survive_day/scoring.py','route3/explore_first.py')
slide('老师和学生，谁在做决定？','当前十图由自定义控制器执行。迁回路线 3 时，保留视觉和底层动作，让学生学习选技能。')
pair(182,'共享感知负责定位','用 YOLO 定位树干和动物。检测框提供位置和大小，模型仍需决定下一步做什么。',68,699)
pair(330,'让当前控制器当老师','记录它在每个决策点看到的信息，以及它选择转头找树、继续采木还是向外探索。',68,699)
pair(478,'让学生接管选择','先用 BC 学选择，再验证 PPO 和持续模仿损失。测试时撤掉老师的选择逻辑，保留安全保护。',68,699)
frame('02',829,193,357,'47 号 · 接近已锁定的树干')
note(40,'我们要分清两个角色。上场的控制器决定什么时候找树、什么时候继续砍。它也可以作为老师，把这些选择录下来。学生能看到相同的检测框、库存和时间，却看不到老师的答案。在测试时，撤掉老师的选择逻辑，才能判断学生能否自己决定下一步。这是向路线三迁移的第一步。今天的十图数据，仍然来自自定义控制器。','作业说明 §3、§5.3','route3/student_opening.py、learn_opening18.py','route3/sprint18/47/frames.npz')
slide('采木时，脱困率提高了，首木反而更少','历史 BC 对照用了相同的 6 张留出地图，每局 2,400 刻。两组出生位置不同。')
frame('00',68,190,286,'开局有多棵树')
frame('02',387,190,286,'对准同一棵树')
frame('03',706,190,286,'树干断开，开始找掉落物')
txt('数字',1023,242,198,74,'248 刻',42,blue,true)
txt('数字注',1023,327,185,81,'第一块原木\n进入背包',24,ink)
txt('结论',68,536,1160,103,'普通 BC 的受阻恢复率为 20/22，首木入包 2/6 局。场景加权后分别为 29/31 和 0/6 局。\n新版改用目标锁定与背包确认。上图是 47 号实录，单局只说明动作过程。',23,navy,true)
note(45,'行为克隆就是让学生根据画面和状态猜老师会选什么动作。我们试着提高受阻恢复等场景的训练权重，恢复率稍有上升，但六局里没有一次拿到首木。为什么能脱困也没木头？看左边，转偏一点就可能换目标，走得动却没有走向同一棵树。这和第七讲里自动驾驶偏航后的误差累积很像。现在我们锁住一棵树，观察断块，再用背包确认。两组出生位置不同，不能说加权必然有害。','Lec 7，第 79 至 82 页','experiments/wood_scene_bc_20261211/game_validation/comparison.json、manifest.json','route3/sprint18/47/result.json、frames.npz')
slide('追上转角的牛，关键在出剑后刹住','自制场地每局只有一只动物，开局持木剑，限时 600 刻。每版测试 8 个场景。')
frame('12',68,191,264,'第 100 刻 · 出剑')
frame('13',357,191,264,'第 104 刻 · 受击变红')
frame('19',646,191,264,'掉落出现，398 刻入包')
txt('对照组',949,201,280,56,'获得肉的局数',26,navy,true)
for(const [i,v] of ['原策略       7 / 8','光流初版    5 / 8','修正后       8 / 8'].entries())txt('对照'+i,949,270+i*60,270,50,v,26,i===2?blue:ink,i===2)
txt('分析',68,537,1145,88,'YOLO 负责重新定位，光流补足帧间移动。出剑后继续瞄准，暂缓前进。\n自制场地测的是追击能力，野外还要先找到猎物。',25,ink)
note(40,'最难的是转角的牛。出剑后继续往前冲，目标就会滑到视野外。我们用光流估计画面里目标的移动，第一版从七局成功降到五局。修正后，贴脸就刹车，视角仍然跟随。看这里，牛变红只能说明可能命中，到三百九十八刻肉进背包才算成功。修正版八局都有肉，但每个场景只跑一次，动物路线也会变，不能把增益全算给光流。','route3/arena07/对照.md、REPORT.md','route3/arena07/79215/frames.npz')
slide('从模仿到试错，庇护策略学到了什么？','历史训练先用 10,000 条示范做 BC，再用 PPO 更新策略，同时保留逐渐减弱的模仿损失。')
table([['庇护训练顺序','成功局数','平均回报'],['第 1 至 11 局','5 / 11','11.97'],['第 12 至 22 局','10 / 11','25.65'],['第 23 至 33 局','9 / 11','22.58'],['第 34 至 44 局','10 / 11','30.09']],[240,189,182],195,307)
txt('实例',737,187,466,55,'两局都没受伤，回报却不同',28,blue,true)
txt('实例内容',737,252,470,217,'1621 号未下挖，只得无伤奖励，回报为 2。\n\n1119 号第 128 刻封顶，获得 29 点里程碑奖励和 4 点成就奖励，回报为 33。',24,ink)
txt('训练边界',68,533,1150,89,'训练中庇护成功 34/44 局，采木仅 0/19 局，没有整日训练局。\n因此我们只测试让模型选择庇护动作。训练回报上升能否转化为整日收益？',24,navy,true)
note(50,'真正的强化学习发生在这里。先用一万条示范学老师的动作，再让策略自己与环境交互。举两个例子，两局都没有受伤，一局没挖坑，回报只有二。另一局下挖并封顶，回报三十三。我们用 GAE 估计动作比预期好多少，再用 PPO 调整动作概率，同时逐渐减轻模仿约束。看左边，把四十四局庇护按顺序分成四组，后期的训练回报更高。但采木十九局没有一次成功，所以只让模型参与庇护对照。','第 7 讲第 63、66 页','project/mc_hw/runs/full_run/bc/console.log、ppo/episodes.jsonl、ppo/metrics.jsonl','route3/AUDIT.md，历史训练总局数超预算，仅供诊断')
const pairs=JSON.parse(fs.readFileSync('brief/pairs.json'))
const arms=['rules','bc','dapg'], maps=['23','503','11']
const rows=maps.map(seed=>[seed,...arms.map(arm=>String(pairs[seed][arm].elapsed??'未封顶'))])
const counts=arms.map(arm=>maps.filter(k=>pairs[k][arm].ok).length)
const decisions=maps.flatMap(k=>arms.slice(1).map(a=>pairs[k][a]))
const total=key=>decisions.reduce((n,r)=>n+r[key],0)
slide('新版中，模型何时改变了封顶决策？','三张地图复用各自的出生位置。表中为进入庇护到确认封顶的耗时，单位为刻。')
table([['地图','规则','BC','DAPG'],...rows,['整日存活',...counts.map(v=>v+' / 3')]],[174,151,150,157],192,312)
txt('分歧',755,188,458,68,total('diff')+' / '+total('queries')+' 次',45,blue,true)
txt('同帧解读',756,269,452,225,'相同观测和可选动作下，两模型给出不同选择。每次只执行其中一个。\n\n23 号坑深两格时，规则继续下挖。两模型先封顶，首次放置都失败。',24,ink)
txt('边界',68,531,1155,95,'11 号只有规则组死亡，但 BC 和 DAPG 在各自局内都没有改选规则首选。\n三组进入庇护的时刻与地形不同。旧 DAPG 权重超出训练预算，仅作诊断。',23,navy,true)
note(55,'这次三组使用同一版本，复用各自的出生位置。二十三号坑深两格时，规则继续下挖，两个模型都想先封顶，第一次都没放上。最后规则用一百二十八刻，两个模型用一百八十刻左右。再看十一号，两个模型都活下来了，能不能说是模型救了它？不能。它们在各自局内都没有改变规则首选，进入庇护的时间和地形却不同。我们同时记录了两个模型面对相同输入的选择，二十三次有四次分歧。历史权重超出预算，只用于诊断。','route3/paired18/决策对照.md、同帧选择.csv','route3/sprint18、route3/AUDIT.md')
slide('整日联测中，哪些任务能按时完成？','自然出生，空背包，冻结权重。以下是本地开发联测，已结束 '+d.n+' 局。')
const c=k=>d[k]+' / '+d.n
table([['白天任务','达成局数','生存与采矿','达成局数'],['探索 32 格',c('explore'),'进入采矿',c('mine')],['三木',c('wood'),'取得煤炭',c('coal')],['放置工作台',c('craft'),'火把',c('torch')],['木镐',c('tools'),'早期庇护',c('shelter')],['获得肉',c('hunt'),'入夜',c('nightfall')],['进食',c('eat'),'整日存活',c('survive_day')]],[330,225,350,235],176,355)
txt('数据边界',68,547,1145,83,'共 '+d.cap+' 局确认封顶，'+d.stay+' 局连续留守 400 刻。47、307 号参与过视觉数据构建。\n这些结果反映当前版本在课程地图上的表现，不能估计新地图的泛化能力。',23,ink)
note(40,'按每个任务自己的时限计分。比如十一号最后合成了木镐，却错过三木时限。还有一个值得复盘的结果。整组 '+d.mine+' 局入矿，'+d.coal+' 局获得煤炭。看一百四十九号，它在七千二百六十六刻退出采矿，七十二刻后才在庇护阶段拿到煤。所以我们不能把这次火把得分直接归给分层挖矿。课程图也参与过开发，不能当成全新测试集。','route3/sprint18/config.json、149/result.json','route3/vision_day.py')
slide('模型没学好封顶，示范里有什么？','回查 10,000 条历史专家示范，发现了两个影响训练和验证的问题。')
pair(180,'111 条封顶示范中，有 105 条来自同一局','1299 号专家反复尝试封顶，最终没有成功。高频出现的动作可能恰好是反复失败的尝试。',68,1120)
pair(322,'按旧版默认划分，512 条验证样本中没有一次封顶或下挖','其中 256 条是潜行，202 条是前进。只看总体准确率，很难知道模型是否能在坑里做对选择。',68,1120)
pair(464,'下一步优先补成功示范','按地图留出验证集，单独检验下挖和封顶。新模型能否接管，仍要看整日存活与失败局。',68,1120)
note(35,'最后我们回头查老师的示范。居然有一百零五条封顶标签来自同一场失败局。而按旧版默认划分，验证时连一次封顶都没考过。这解释了为什么不能只看总体准确率，但还不能断定模型失败的原因。下一步先按地图验证关键动作，再对照整局存活。这是我们这次最重要的收获。','project/mc_hw/runs/full_run/demo/demo_0.npz 及对应逐局记录','route3/bc_folds.py、il_review/分组检查.md')
slide('附录｜历史三基线与当前联测','历史记录每组 10 张课程地图。当前联测使用了不同版本，不能直接计算提升幅度。')
table([['策略','存活中位数（刻）','数据来源'],['空操作','17,949.5','历史归档'],['随机宏动作','23,177.5','历史归档'],['白天脚本','17,356','历史归档'],['旧学习策略','23,963.5','历史归档，权重待核对'],['当前自定义策略',d.median.toLocaleString('en-US'),'本地联测 '+d.n+' 局']],[349,343,448],184,336)
txt('核查',68,543,1146,86,'正式比较要通过 evaluate(agent) 统一复测，保存逐种子记录、回放和模型标识。\n三基线用于衡量整体表现，庇护三组对照用于检查单个模块。',23,ink)
note(0,'答疑备用，不计入六分钟。旧策略报告与包内权重哈希不一致。历史中位数只供追溯，不作为正式同版对照。','route3/AUDIT.md','队友归档 results 下的 noop、random_macro、daytime、policy 四份 JSON')
slide('附录｜采矿要给过夜留出退路','47 号地图实录。采矿在第 6,000 刻开始，受阻后提前结束，第 11,710 刻确认封顶。')
frame('23',68,193,266,'沿相邻两格交替下挖')
frame('25',359,193,266,'到目标深度后横挖')
pair(185,'就地下挖，分三层找煤','深度 6 格和 9 格各短探两步再回井口，12 格处潜行横挖。受阻时换向。',667,542)
pair(346,'最迟第 12,000 刻转入庇护','就地再挖 2 至 3 格，用泥土或圆石封顶。检查材料消耗、遮挡和呼吸，再蹲守。',667,542)
txt('短测',68,538,1140,82,'三局预置原木的短测都完成分层横挖和封顶，均未获煤。\n149 号整局在第 7,266 刻退出采矿，转入庇护后才在第 7,338 刻获煤。',25,ink)
note(0,'过去返程找矿会耗掉很多时间，现在就地向下挖。我们站在两格交界处交替开挖，尽量保留脚下支撑，随后在三个深度横向探索。这样做仍有掉入洞穴的风险。受阻或到时就停下来，继续挖一个浅坑并封顶。封顶后还会检查能否持续留守四百刻。三局预置原木的短测都能完成动作，但一块煤也没拿到。','route3/local_shaft.py、night.py、night_upgrade.py','route3/shaft05、shaft06、sprint18/47')
slide('附录｜历史庇护阶段为什么暂时保留规则？','历史对照每组 10 局。只在庇护有多个合法动作时，才允许模型改选。')
table([['选择方式','整日存活','存活中位数','封顶耗时¹'],['规则','10 / 10','23,999','154.5'],['BC','9 / 10','23,996.5','134'],['DAPG','6 / 10','23,987','317.5']],[183,161,196,188],199,279)
txt('改选',846,190,362,76,'30 次',50,blue,true)
txt('改选说明',847,272,363,179,'DAPG 把封顶改成了潜行。\n\n共 109 次决策，32 次改选。另 2 次把下挖改成潜行。',24,ink)
txt('边界',68,511,1140,114,'¹ 时间单位为刻。封顶耗时只取成功局的中位数。出生位置和白天经历未配对。\n历史权重对应 166 局，超过课程 100 局上限，仅作诊断。',25,navy,true)
note(0,'看存活中位数，规则和 DAPG 只差十二刻，但看整日成功局数，相差四局。因为多数局都接近时间上限，中位数容易掩盖早死的少数局。BC 在成功封顶的局里中位耗时更短，但整日存活少一局。DAPG 改了三十二次，其中三十次把封顶换成了潜行。这是值得查的现象，但两场死亡里模型一次都没改选，说明还有别的原因。旧权重也超出了局数预算，所以当前先保留规则，后续要做起点配对的验证。','route3/REVIEW_30.md、AUDIT.md','route3/coal/arms01/REPORT.md、decisions.csv','作业说明 §7')
fs.writeFileSync('brief/notes.json',JSON.stringify(notes))
await (await PresentationFile.exportPptx(p)).save('brief/生存决策.pptx')
for(let i=0;i<num;i++){const b=await p.export({slide:p.slides.getItem(i),format:'png',scale:0.6});fs.writeFileSync('brief/s'+i+'.png',new Uint8Array(await b.arrayBuffer()))}
console.log('slides',num,clock)

