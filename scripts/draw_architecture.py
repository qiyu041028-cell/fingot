from pathlib import Path
from html import escape
import cairosvg
from PIL import ImageFont

ROOT=Path(__file__).resolve().parents[1]
OUTPUT=ROOT/'results'/'figures'
W,H=1600,1010
INK='#14283C'; TEXT='#34485B'; MUTED='#63758A'; LINE='#CFDAE4'; BLUE='#356A9A'; TEAL='#087F82'; PURPLE='#7853A8'; AMBER='#9E641F'; WHITE='#FFFFFF'; PALE='#F7FAFD'; TEALPALE='#EAF6F4'; BLUEPALE='#EDF4FA'; PURPLEPALE='#F3EFF9'; AMBERPALE='#FFF6E9'
parts=[f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" role="img" aria-labelledby="title desc"><title id="title">FinGOT architecture</title><desc id="desc">Offline LLM operator construction, causal market representation, two-round dynamic operator Transformer, forecast and portfolio linear program, decision-focused training, weekly updates, and continuous account.</desc>']
parts.append('<defs>'+''.join(f'<marker id="{name}" markerWidth="7" markerHeight="7" refX="6" refY="3.5" orient="auto" markerUnits="strokeWidth"><path d="M0 0 L7 3.5 L0 7 Z" fill="{color}"/></marker>' for name,color in [('arrow',BLUE),('teal',TEAL),('purple',PURPLE),('gray',MUTED)])+'</defs>')

def rect(x,y,w,h,fill=WHITE,stroke=LINE,r=9,sw=1.4):
    parts.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{r}" fill="{fill}" stroke="{stroke}" stroke-width="{sw}"/>')
def txt(x,y,s,size=17,weight=400,color=TEXT,anchor='start',italic=False):
    parts.append(f'<text x="{x}" y="{y}" font-family="Inter, Lato, Arial, sans-serif" font-size="{size}" font-weight="{weight}" fill="{color}" text-anchor="{anchor}"'+(' font-style="italic"' if italic else '')+f'>{escape(s)}</text>')
def path(d,color=BLUE,width=2.2,arrow='arrow',dash=None):
    parts.append(f'<path d="{d}" fill="none" stroke="{color}" stroke-width="{width}" stroke-linecap="round" stroke-linejoin="round"'+(f' stroke-dasharray="{dash}"' if dash else '')+(f' marker-end="url(#{arrow})"' if arrow else '')+'/>')
def chip(x,y,w,s,color=TEAL,fill=TEALPALE):
    rect(x,y,w,25,fill,'none',12,0);txt(x+w/2,y+17,s,12.5,650,color,'middle')
def panel(x,y,w,h,index,title,color=BLUE):
    rect(x,y,w,h,PALE,LINE,13,1.5);rect(x+16,y+16,34,27,color,'none',5,0);txt(x+33,y+35,index,15,700,WHITE,'middle');txt(x+60,y+36,title,20,700,INK)
def card(x,y,w,h,title,lines,fill=WHITE,accent=BLUE,subtitle_size=15.5,title_size=19):
    rect(x,y,w,h,fill,LINE,8,1.25)
    txt(x+13,y+25,title,title_size,700,INK)
    for i,line in enumerate(lines):txt(x+13,y+48+19*i,line,subtitle_size,400,TEXT)
def connector_label(x,y,s,color=MUTED,anchor='middle',size=13): txt(x,y,s,size,550,color,anchor)

rect(0,0,W,H,WHITE,'none',0,0)
# header
rect(39,35,9,53,TEAL,'none',3,0)
txt(61,62,'FinGOT',38,750,INK)
txt(242,61,'Operator tokenization & decision-focused learning',28,650,INK)
txt(62,87,'Discrete–continuous operators  /  recurrent global attention  /  weekly walk-forward research',17,400,MUTED)
chip(1371,41,188,'ARCHITECTURE OVERVIEW',TEAL,TEALPALE)
# Offline design lane
rect(40,110,1520,105,'#F6F9FC',LINE,12,1.4)
txt(57,135,'OFFLINE DESIGN',13,750,PURPLE)
txt(57,160,'LLM-guided construction',20,700,INK)
txt(57,182,'No API call at prediction time',15.5,400,MUTED)
card(356,125,265,74,'Domain specification',['Market fields • task • constraints'],WHITE,PURPLE,14.5,18)
card(657,125,260,74,'LLM-generated operator',['Conditional matrix + bilinear map'],WHITE,PURPLE,14.5,18)
card(953,125,297,74,'Restricted operator runtime',['AST • shape • finite • autograd'],WHITE,PURPLE,14.5,18)
card(1286,125,255,74,'Frozen operator source',['16 channels • 4,756 params'],PURPLEPALE,PURPLE,14.5,18)
path('M621 162 H650',PURPLE,2.1,'purple');path('M917 162 H946',PURPLE,2.1,'purple');path('M1250 162 H1279',PURPLE,2.1,'purple')
# Main panels
panel(40,244,335,449,'01','Market representation',BLUE)
panel(396,244,771,449,'02','Dynamic Operator Transformer',TEAL)
panel(1188,244,372,449,'03','Prediction & allocation',BLUE)
chip(951,260,198,'2 ROUNDS · SHARED LAYERS',TEAL,TEALPALE)
# offline pointer to core boundary, through whitespace
path('M1413 199 V230 H1082 V242',PURPLE,2.0,'purple','6 5')
connector_label(1250,225,'compiled program',PURPLE)
# left data blocks
card(60,306,295,83,'OKX market panel',['50 perpetuals · 5 min OHLCVA','Mark prices · realized funding'],WHITE,BLUE,15.5,18.5)
path('M208 389 V407')
card(60,410,295,80,'Causal market state',['29 node features · 8 edge features','24 × 6 local observations'],WHITE,BLUE,15.0,18.5)
path('M208 490 V500 H131 V511',BLUE,2.0);path('M208 500 H287 V511',BLUE,2.0)
rect(60,514,142,99,BLUEPALE,LINE,8);txt(72,536,'Two-level RVQ',17,700,INK)
for i in range(4):rect(72+i*15,548,12,12,('#C2D9EC' if i%2==0 else '#6F9CC3'),'none',2,0)
path('M138 554 H155',BLUE,1.5,'arrow');rect(162,548,22,12,'#6F9CC3','none',2,0)
txt(72,581,'32 / 16 codes',14.5,550,TEXT);txt(72,601,'c₁, c₂',16,650,BLUE)
rect(213,514,142,99,TEALPALE,LINE,8);txt(225,536,'Continuous',17,700,INK)
# little continuous waveform
path('M225 559 L235 555 L246 564 L259 551 L272 558 L286 547 L299 561 L312 553 L327 558 L342 549',TEAL,1.8,None)
txt(225,581,'State x, edges e',14.5,550,TEXT);txt(225,601,'RVQ residual r',14.5,550,TEAL)
path('M131 613 V624 H208 V633',BLUE,2.0);path('M287 613 V624 H208',TEAL,2.0,None)
rect(60,636,295,38,WHITE,LINE,7);txt(208,659,'Joint code c + x + e + local sequence',14,650,INK,'middle')
# primary input routing
path('M355 655 H384 V348 H418',BLUE,2.2,'arrow')
# central upper inputs
card(420,308,218,82,'Operator state',['xᵏ = clip(x + Wₛsᵏ)','s⁰ = 0'],TEALPALE,TEAL,15.5,18)
card(660,308,224,82,'Joint code / edges',['c = [E₁, E₂, Wᵣr]','Fixed market observations'],WHITE,TEAL,14.5,18)
card(906,308,238,82,'Local encoding',['GRU + state projection','Initial hidden h⁰'],WHITE,BLUE,15.5,18)
path('M529 390 V416',TEAL,2.1,'teal');path('M772 390 V402 H593 V416',TEAL,2.1,'teal');path('M1025 390 V416',BLUE,2.1,'arrow')
# operator, token, attention. large middle group
rect(420,420,218,134,TEALPALE,'#A8D3CF',9,1.5)
txt(434,446,'Joint operator Oᵏ',19,700,INK)
txt(434,470,'A(c)xᵏ',20,650,TEAL)
txt(434,492,'W₂(hᵢ * hⱼ)',19,650,TEAL)
txt(434,518,'* = elementwise product',14.5,500,TEXT)
txt(434,539,'Node and relation paths',13.5,400,MUTED)
rect(660,420,224,134,WHITE,LINE,9,1.4)
txt(674,446,'Operator tokens',19,700,INK)
# small tokens
for i in range(8):rect(674+i*20,460,15,18,('#DAEDE9' if i%3 else '#86C5BE'),'none',2,0)
txt(674,503,'Projection + gated fusion',14.5,550,TEXT)
txt(674,523,'Relation token τᵢⱼ',17,650,TEAL)
txt(674,541,'Continuous edge information',13.5,400,MUTED)
rect(906,420,238,134,BLUEPALE,'#B8CCDF',9,1.4)
txt(920,446,'Global attention × 2',19,700,INK)
txt(920,470,'qᵢ · kⱼ / √d + b(e)',18,600,BLUE)
txt(920,493,'Vⱼ + τᵢⱼ',19,600,BLUE)
txt(920,518,'4 edge-bias heads',14.5,500,TEXT)
txt(920,539,'Residual · FFN · normalization',13.8,400,MUTED)
path('M638 478 H657',TEAL,2.2,'teal');path('M884 478 H903',TEAL,2.2,'teal')
# node gate and update
rect(660,596,224,65,TEALPALE,'#A8D3CF',8,1.4)
txt(674,620,'State update',18,700,INK)
txt(674,645,'sᵏ⁺¹ = tanh(sᵏ + Δs)',17,600,TEAL)
rect(906,596,238,65,WHITE,LINE,8,1.4)
txt(920,620,'Node-gated hidden state',17.5,700,INK)
txt(920,644,'h ← LN(h + gate · WₒOᵏ)',15,600,TEXT)
path('M1025 554 V593',BLUE,2.2,'arrow')
path('M530 554 V574 H946 V593',TEAL,1.9,'teal')
connector_label(720,570,'node operator path',TEAL)
path('M906 629 H887',TEAL,2.2,'teal')
# feedback goes round bottom-left, outside modules
path('M772 661 V680 H409 V375 H418',TEAL,2.3,'teal')
# white label backing (line y680)
rect(460,669,194,19,PALE,'none',2,0);txt(557,683,'recompute for k = 1',13,650,TEAL,'middle')
# final hidden to prediction (right side)
path('M1144 627 H1177 V355 H1208',BLUE,2.2,'arrow')
# right forecasting
rect(1210,306,328,127,BLUEPALE,'#B8CCDF',9,1.4)
txt(1225,333,'Multi-horizon forecasting',20,700,INK)
txt(1225,358,'Price returns',16,650,BLUE)
for i,s in enumerate(['4h','12h','24h','72h']):
    x=1346+i*44;rect(x,341,37,25,'#D6E6F3' if i==2 else WHITE,'#B8CCDF',5,1);txt(x+18.5,358,s,13.5,650,BLUE,'middle')
txt(1225,386,'Future holding funding (24h)',15.5,550,TEXT)
txt(1225,408,'Log variance · likelihood only',15,400,MUTED)
txt(1225,425,'Price head: prior + bounded residual',13.2,400,MUTED)
path('M1374 433 V450',BLUE,2.2,'arrow')
rect(1210,453,328,35,WHITE,LINE,7);txt(1374,476,'Expected net return = μ₂₄ − f̂',17,650,INK,'middle')
path('M1374 488 V507',BLUE,2.2,'arrow')
rect(1210,510,328,151,PURPLEPALE,'#D3C5E5',9,1.4)
txt(1225,537,'Cost-aware portfolio LP',20,700,INK)
txt(1225,564,'max  â · w − κ ‖w − w⁻‖₁',19,650,PURPLE)
txt(1225,588,'Net = 0  ·  gross ≤ 100%',15.5,500,TEXT)
txt(1225,609,'|wᵢ| ≤ 10%  ·  turnover ≤ 75%',15.5,500,TEXT)
txt(1225,630,'Top-30 liquidity · exit constraints',15.5,500,TEXT)
txt(1225,650,'Target weights w*',14.5,650,PURPLE)
# lower lane
panel(40,720,1127,225,'04','Training & rolling updates',PURPLE)
panel(1188,720,372,225,'05','Continuous account',AMBER)
card(60,777,294,139,'Matured historical labels',['4 / 12 / 24 / 72h returns','72h maturity at weekly cutoff','Realized holding funding','Prediction / ranking targets'],WHITE,BLUE,15.5,18)
card(385,777,323,139,'Weekly warm-start',['~365d history · Friday cutoff','Frozen RVQ and normalization','Prediction → economic fine-tuning','Prior-week model initialization'],WHITE,PURPLE,15.5,18)
rect(739,777,405,139,PURPLEPALE,'#D3C5E5',9,1.4)
txt(754,804,'Decision-focused training',19,700,INK)
txt(754,829,'Predictive loss + SPO+ oracle objective',15.5,550,TEXT)
txt(754,854,'Realized / shifted-return LP solves',15.5,550,TEXT)
txt(754,878,'Training gradient → model parameters',15.5,550,PURPLE)
txt(754,901,'Same feasible set and prior holdings',14,400,MUTED)
path('M354 844 H382',PURPLE,2.0,'purple');path('M708 844 H736',PURPLE,2.0,'purple')
# dashed feedback to model; visible label in gutter
path('M941 777 V697',PURPLE,2.3,'purple','6 5')
# label to side in top lower header blank space
connector_label(964,753,'parameter update',PURPLE,'start',13)
# daily account connection
path('M1374 661 V717',BLUE,2.3,'arrow')
rect(1210,777,328,139,AMBERPALE,'#E3CFAC',8,1.4)
txt(1225,804,'Daily simulated execution',19,700,INK)
txt(1225,829,'Realized price P&L + funding',15.5,500,TEXT)
txt(1225,853,'Fees · spread · impact · turnover',15.5,500,TEXT)
txt(1225,878,'Equity and holdings persist',15.5,550,TEXT)
txt(1225,901,'Ledger · net return · drawdown',14.5,400,MUTED)
# prior holding feedback, along right gap of panel
path('M1538 869 H1550 V580 H1541',MUTED,1.9,'gray','5 4')
# footer
path('M42 972 H80',BLUE,2.3,'arrow');txt(90,977,'Forward computation',14,500,TEXT)
path('M281 972 H319',TEAL,2.3,'teal');txt(329,977,'Internal state feedback',14,500,TEXT)
path('M545 972 H583',PURPLE,2.2,'purple','6 5');txt(594,977,'Training / offline update',14,500,TEXT)
path('M825 972 H863',MUTED,1.9,'gray','5 4');txt(874,977,'Portfolio state',14,500,TEXT)
txt(1558,977,'Design overview · retrospective research protocol',13.5,450,MUTED,'end')
parts.append('</svg>')
svg='\n'.join(parts)
OUTPUT.mkdir(parents=True,exist_ok=True)
(OUTPUT/'architecture.svg').write_text(svg,encoding='utf-8')
cairosvg.svg2png(bytestring=svg.encode(),write_to=str(OUTPUT/'architecture.png'),output_width=3200,output_height=2020)
print(OUTPUT/'architecture.svg',OUTPUT/'architecture.png')
