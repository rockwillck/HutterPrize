#!/usr/bin/env python3
import os

base = os.path.expanduser('~/hutter_work/build_p0_v10_prune/src')

def rep1(text, old, new, label):
    c = text.count(old)
    assert c == 1, f'{label}: count={c} for {old!r}'
    return text.replace(old, new, 1)

# 1. src/cmx_meas.h
p_meas = os.path.join(base, 'cmx_meas.h')
s = open(p_meas).read()
s = rep1(s,
    'inline int g_fwoff = 0;',
    'inline int g_fwoff = 0;\n'
    '// CMX_FXPRUNE: 0=release, 1=prune Set A+B (215 slots, ~885 MiB tables, keep cmcr2[0]),\n'
    '// 2=Set B only (cmcr[0..8]+cmcr2[1..3]+dcsm2, 108 slots), 3=Set A only (107 slots)\n'
    'inline int g_fxprune = 0;\n'
    'inline unsigned g_l0_inputs = 563;',
    'cmx_meas decl')
s = rep1(s,
    '  g_fwoff = (int)Env("CMX_FWOFF");',
    '  g_fwoff = (int)Env("CMX_FWOFF");\n  g_fxprune = (int)Env("CMX_FXPRUNE");',
    'cmx_meas read')
s = rep1(s,
    '  g_hook = Observe() || g_mixrow == 1 || g_mixrow == 2 || g_z3_mul != 1.0f || g_mixtel || g_semtel || g_skip_on ||\n'
    '           g_sem_kcen0 || g_wl_text || g_semtop || g_adm || g_tauc_set || g_semin || g_nsk ||\n'
    '           g_semdump != nullptr || g_matchdump != nullptr || g_fxls || g_cm_ticks || g_valtel;',
    '  g_hook = Observe() || g_mixrow == 1 || g_mixrow == 2 || g_z3_mul != 1.0f || g_mixtel || g_semtel || g_skip_on ||\n'
    '           g_sem_kcen0 || g_wl_text || g_semtop || g_adm || g_tauc_set || g_semin || g_nsk ||\n'
    '           g_semdump != nullptr || g_matchdump != nullptr || g_fxls || g_cm_ticks || g_valtel || g_fxprune;',
    'cmx_meas g_hook')
s = rep1(s,
    '      g_fwoff || g_cm_ticks || g_valtel) {',
    '      g_fwoff || g_cm_ticks || g_valtel || g_fxprune) {',
    'cmx_meas cfg if')
s = rep1(s,
    'fxls=%d fwoff=%d cm_ticks=%d valtel=%d valtel_groups=%s\\n",',
    'fxls=%d fwoff=%d fxprune=%d cm_ticks=%d valtel=%d valtel_groups=%s\\n",',
    'cmx_meas cfg fmt')
s = rep1(s,
    'g_fxls, g_fwoff, g_cm_ticks, g_valtel,',
    'g_fxls, g_fwoff, g_fxprune, g_cm_ticks, g_valtel,',
    'cmx_meas cfg args')
s = rep1(s,
    '  g_fwoff = 0;',
    '  g_fwoff = 0;\n  g_fxprune = 0;',
    'cmx_meas entryapply')
open(p_meas, 'w').write(s)

# 2. src/mixer/mixer.cpp
p_mix = os.path.join(base, 'mixer', 'mixer.cpp')
s = open(p_mix).read()
s = rep1(s,
    '  if (inputs_size_ != 563 &&\n      inputs_size_ != 24) {',
    '  if (cmx_meas::g_fxprune && (inputs_size_ == cmx_meas::g_l0_inputs || inputs_size_ == 24 ||\n'
    '      (inputs_size_ == 26 && cmx_meas::g_semin == 2))) {}\n  else\n'
    '  if (inputs_size_ != 563 &&\n      inputs_size_ != 24) {',
    'mixer.cpp whitelist')
open(p_mix, 'w').write(s)

# 3. src/predictor.cpp
p_pred = os.path.join(base, 'predictor.cpp')
s = open(p_pred).read()
s = rep1(s,
    '  unsigned long long input_size = GetNumModels();\n  layers_[0].SetNumModels(input_size);',
    '  unsigned long long input_size = GetNumModels();\n  cmx_meas::g_l0_inputs = (unsigned)input_size;\n  layers_[0].SetNumModels(input_size);',
    'predictor g_l0_inputs')
open(p_pred, 'w').write(s)

# 4. src/models/fxcmv1.cpp
p_fx = os.path.join(base, 'models', 'fxcmv1.cpp')
s = open(p_fx).read()

s = rep1(s,
    'const int num_models = 531 + 0;',
    'constexpr int num_models_max = 531 + 0;\n'
    'static inline bool fx_prune_a() {\n'
    '#if PORT_CMX_MEAS\n'
    '  return cmx_meas::g_fxprune == 1 || cmx_meas::g_fxprune == 3;\n'
    '#else\n'
    '  return false;\n'
    '#endif\n'
    '}\n'
    'static inline bool fx_prune_b() {\n'
    '#if PORT_CMX_MEAS\n'
    '  return cmx_meas::g_fxprune == 1 || cmx_meas::g_fxprune == 2;\n'
    '#else\n'
    '  return false;\n'
    '#endif\n'
    '}\n'
    'static inline int eff_num_models() {\n'
    '  return num_models_max - (fx_prune_a() ? 107 : 0) - (fx_prune_b() ? 108 : 0);\n'
    '}\n'
    'static inline int eff_mx1_ncount() {\n'
    '  const int n = 544 - (fx_prune_a() ? 107 : 0) - (fx_prune_b() ? 108 : 0);\n'
    '  return (n + 15) & -16;\n'
    '}',
    'fxcm num_models')

s = rep1(s,
    'static_assert(((((num_models) + 15) & -16) & 15) == 0 || !1,\n'
    '    "the rounded-up mxA2 row width is not a multiple of 16"\n    "");\n'
    'static_assert((((num_models) + 15) & -16) <= num_models + 64,\n'
    '    "the reserve behind model_predictions1 does not cover the "\n    "rounded-up row width.");\n'
    'short *model_predictions1 = nullptr, *model_predictions1_ptr = nullptr;\n'
    'alignas(64) unsigned char model_prediction_present[num_models] = {};',
    'static_assert(((((num_models_max) + 15) & -16) & 15) == 0 || !1,\n'
    '    "the rounded-up mxA2 row width is not a multiple of 16"\n    "");\n'
    'static_assert((((num_models_max) + 15) & -16) <= num_models_max + 64,\n'
    '    "the reserve behind model_predictions1 does not cover the "\n    "rounded-up row width.");\n'
    'short *model_predictions1 = nullptr, *model_predictions1_ptr = nullptr;\n'
    'alignas(64) unsigned char model_prediction_present[num_models_max] = {};',
    'fxcm static_asserts')

s = rep1(s,
    '    if (prediction_index >= num_models) return;',
    '    if ((int)prediction_index >= eff_num_models()) return;',
    'fxcm AddPredictionClipped')

# Init()
s = rep1(s,
    '    maps2.Init(16 - (1),8);',
    '    if (!fx_prune_a()) maps2.Init(16 - (1),8);',
    'init maps2')
s = rep1(s,
    '    dcsm2.Init(27,3, &STA7[0][0] );',
    '    if (!fx_prune_b()) dcsm2.Init(27,3, &STA7[0][0] );',
    'init dcsm2')
s = rep1(s,
    '    x.mxInputs1.ncount=544 + 0 + 0;',
    '    x.mxInputs1.ncount=eff_mx1_ncount();',
    'init ncount')
s = rep1(s,
    '        mxA2[i].setTxWx((((num_models) + 15) & -16),model_predictions1);',
    '        mxA2[i].setTxWx((((eff_num_models()) + 15) & -16),model_predictions1);',
    'init mxA2')

for pat, fn in [
    ('    cmC2[7].Init((2*4096*4096), 1, c_s[7], c_s3[7],&STA5[0][0], c_s4[7],0xf0,1,&st2_p1[0]);', 'fx_prune_a'),
    ('    cmC2[8].Init((8*4096*4096), 4, c_s[8], c_s3[8],&STA4[0][0], c_s4[8],0x00,1,&st2_p1[0]);', 'fx_prune_a'),
    ('    cmC4[1].Init((8*32*4096), 3, c_s[10],c_s3[10],&STA7[0][0],c_s4[10],0x00,1);', 'fx_prune_a'),
    ('    cmC4[2].Init((8*32*4096), 4, c_s[11],c_s3[11],&STA2[0][0],c_s4[11],0x00,1);', 'fx_prune_a'),
    ('    cmC4[3].Init((256*4096), 2, c_s[16],c_s3[16],&STA1[0][0],c_s4[16],0x00,0);', 'fx_prune_a'),
    ('    cmC2[11].Init((8*4096*4096), 5, c_s[19],c_s3[19],&STA5[0][0],c_s4[19],0xf0,1,&st2_p1[0]);', 'fx_prune_a'),
    ('    cmC2[12].Init((8*4096*4096), 2, c_s[20],c_s3[20],&STA6[0][0],c_s4[20],0xf0,1,&st2_p1[0]);', 'fx_prune_a'),
    ('    cmC[3].Init((64*4096), 2, c_s[22],c_s3[22],&STA2[0][0],c_s4[22],0x00,1,&st2_p1[0]);', 'fx_prune_a'),
    ('    cmC[5].Init((512*4096), 1, c_s[26],c_s3[26],&STA1[0][0],c_s4[26],0xf0,1,&st2_p1[0]);', 'fx_prune_a'),
    ('    cmC4[6].Init((2*16*4096), 1, c_s[5], c_s3[5],&STA6[0][0], c_s4[5],0x00,0);', 'fx_prune_a'),
    ('    cmC4[8].Init((16*4096), 2, c_s[12],c_s3[12],&STA2[0][0],c_s4[12],0x00,1);', 'fx_prune_a'),
    ('    cmC2[20].Init((8*4096*4096), 3, c_s[5], c_s3[5],&STA6[0][0], c_s4[5],0xf0,1,&st2_p1[0]);', 'fx_prune_a'),
]:
    s = rep1(s, pat, f'    if (!{fn}()) {pat.lstrip()}', f'init {pat[:18]}')

s = rep1(s,
    '    cmcr[0].Init((1*4096*4096), 2, c_s[13],c_s3[13],&STA2[0][0],c_s4[13],0xf0,1,&st2_p1[0]);\n'
    '    for (int i=0;i<8;i++)\n'
    '        cmcr[i+1].Init((4096*4096), 3, c_s[13],c_s3[13],&STA6[0][0],c_s4[13],0x00,0,&st2_p1[0]);\n\n'
    '    for (int i=0;i<4;i++)\n'
    '    cmcr2[i].Init((1*4096*4096), 3, c_s[13],c_s3[13],&STA6[0][0],c_s4[13],0x00,0,&st2_p1[0]);',
    '    if (!fx_prune_b()) {\n'
    '        cmcr[0].Init((1*4096*4096), 2, c_s[13],c_s3[13],&STA2[0][0],c_s4[13],0xf0,1,&st2_p1[0]);\n'
    '        for (int i=0;i<8;i++)\n'
    '            cmcr[i+1].Init((4096*4096), 3, c_s[13],c_s3[13],&STA6[0][0],c_s4[13],0x00,0,&st2_p1[0]);\n'
    '    }\n'
    '    cmcr2[0].Init((1*4096*4096), 3, c_s[13],c_s3[13],&STA6[0][0],c_s4[13],0x00,0,&st2_p1[0]);\n'
    '    if (!fx_prune_b()) for (int i=1;i<4;i++)\n'
    '        cmcr2[i].Init((1*4096*4096), 3, c_s[13],c_s3[13],&STA6[0][0],c_s4[13],0x00,0,&st2_p1[0]);',
    'init cmcr/cmcr2')

# reset()
s = rep1(s,
    '                cmC4[1].reset();\n'
    '                cmC4[2].reset();\n\n'
    '                cmC4[4].reset();\n'
    '                cmC4[7].reset();\n'
    '                cmC4[8].reset();\n'
    '                cmC4[6].reset();',
    '                if (!fx_prune_a()) {\n'
    '                    cmC4[1].reset();\n'
    '                    cmC4[2].reset();\n'
    '                }\n'
    '                cmC4[4].reset();\n'
    '                cmC4[7].reset();\n'
    '                if (!fx_prune_a()) {\n'
    '                    cmC4[8].reset();\n'
    '                    cmC4[6].reset();\n'
    '                }',
    'reset cmC4')

# set()
s = rep1(s,
    '        cmC[5].set((fccxt.context&0xff00)+c1+(stream2b&12)*256+(U32(brcxt.cxt+ brcxt.last())<<24));',
    '        if (!fx_prune_a()) cmC[5].set((fccxt.context&0xff00)+c1+(stream2b&12)*256+(U32(brcxt.cxt+ brcxt.last())<<24));',
    'set cmC[5]')

s = rep1(s,
    '            SETS5(cmC2[5]);\n'
    '            SETS3(cmC2[20]);\n'
    '            SETS2(cmC4[8]);',
    '            SETS5(cmC2[5]);\n'
    '            if (!fx_prune_a()) { SETS3(cmC2[20]); SETS2(cmC4[8]); }',
    'sets cmC2[20]/cmC4[8]')

s = rep1(s,
    '            cmC4[8].set(hash(h,worcxt0.Word0(1)));\n'
    '            cmC4[8].set(hash(worcxt1.Word(1),worcxt1.Word(2),h));\n\n'
    '            cmC2[20].set(hash(wt3cxt,word0,(stream3b & 63)));             //hash of current sentance word types with current word and last 2 3bit words\n'
    '            cmC2[20].set(hash(wt3cxt,worcxt2.Word(1),(stream3b & 511)));  //hash of current sentance word types with last worcxt2 word context and last 3 3bit words\n'
    '            cmC2[20].set(hash(wt3cxtW,word0,(stream3b & 63)));            //hash of current sentance word codewords (no Nouns) with current word contex',
    '            if (!fx_prune_a()) {\n'
    '                cmC4[8].set(hash(h,worcxt0.Word0(1)));\n'
    '                cmC4[8].set(hash(worcxt1.Word(1),worcxt1.Word(2),h));\n'
    '                cmC2[20].set(hash(wt3cxt,word0,(stream3b & 63)));\n'
    '                cmC2[20].set(hash(wt3cxt,worcxt2.Word(1),(stream3b & 511)));\n'
    '                cmC2[20].set(hash(wt3cxtW,word0,(stream3b & 63)));\n'
    '            }',
    'set cmC4[8]/cmC2[20]')

s = rep1(s,
    '        cmC4[6].set(h+(worcxt.Type(1)&(0x1FF))+worcxt1.Word(1));',
    '        if (!fx_prune_a()) cmC4[6].set(h+(worcxt.Type(1)&(0x1FF))+worcxt1.Word(1));',
    'set cmC4[6]')

s = rep1(s,
    '        if (c1==ESCAPE || utf8left)\n'
    '            cmC2[7].set(utf8_cx1);\n'
    '        else if (fccxt.cxt==CURLYOPENING)\n'
    '            cmC2[7].set(0);\n'
    '        else\n'
    '            cmC2[7].set(indirectBrByte);\n\n'
    '        if (skipM1) {\n'
    '            SETS3(cmC2[8]);\n'
    '        } else {\n'
    '            cmC2[8].set(((indirectBrByte>>0)&0x7ff)*32 + ((stream4b & 0xfff0) << 16)+BrFcIdx);\n'
    '            cmC2[8].set((stream3bR&0x3fffffff)*4+(stream2b&3));\n'
    '            cmC2[8].set((fccxt.cxt*4) + ((stream3bR & 0x3ffff) << 9 )+BrFcIdx);\n'
    '        }\n'
    '        if (fccxt.cxt==HTLINK)\n'
    '            cmC2[8].sets();\n'
    '        else\n'
    '            cmC2[8].set((c4 & 0xffffff) + ((stream2b << 18) & 0xff000000));',
    '        if (!fx_prune_a()) {\n'
    '            if (c1==ESCAPE || utf8left)\n'
    '                cmC2[7].set(utf8_cx1);\n'
    '            else if (fccxt.cxt==CURLYOPENING)\n'
    '                cmC2[7].set(0);\n'
    '            else\n'
    '                cmC2[7].set(indirectBrByte);\n'
    '            if (skipM1) {\n'
    '                SETS3(cmC2[8]);\n'
    '            } else {\n'
    '                cmC2[8].set(((indirectBrByte>>0)&0x7ff)*32 + ((stream4b & 0xfff0) << 16)+BrFcIdx);\n'
    '                cmC2[8].set((stream3bR&0x3fffffff)*4+(stream2b&3));\n'
    '                cmC2[8].set((fccxt.cxt*4) + ((stream3bR & 0x3ffff) << 9 )+BrFcIdx);\n'
    '            }\n'
    '            if (fccxt.cxt==HTLINK)\n'
    '                cmC2[8].sets();\n'
    '            else\n'
    '                cmC2[8].set((c4 & 0xffffff) + ((stream2b << 18) & 0xff000000));\n'
    '        }',
    'set cmC2[7..8]')

s = rep1(s,
    '        cmC4[1].set( (stream2b & 3) +word00*11);\n'
    '        cmC4[1].set((c4 & 0xffff));\n'
    '        cmC4[1].set(((fc<<11) | c1)+((stream2b&3)<< 18));\n\n'
    '        cmC4[2].set((stream2b & 15)+((stream3b&7) << 6 ));\n'
    '        cmC4[2].set(c1 | ((col * (c1==SPACE)) << 8)|((stream2b & 15) << 16));\n\n'
    '        if (isCategory) cmC4[2].sets();\n'
    '        else cmC4[2].set((wt4cxtW1*191)+word0);\n'
    '        if ((c1==ESCAPE || utf8left) && fc!=SPACE)\n'
    '            cmC4[2].set(utf8_cx2);\n'
    '        else if (c1==ESCAPE || fc==SPACE || utf8left)\n'
    '            cmC4[2].sets();\n'
    '        else\n'
    '            cmC4[2].set((91 * 83* worcxt.Word(1) + 89 * word0));',
    '        if (!fx_prune_a()) {\n'
    '            cmC4[1].set( (stream2b & 3) +word00*11);\n'
    '            cmC4[1].set((c4 & 0xffff));\n'
    '            cmC4[1].set(((fc<<11) | c1)+((stream2b&3)<< 18));\n'
    '            cmC4[2].set((stream2b & 15)+((stream3b&7) << 6 ));\n'
    '            cmC4[2].set(c1 | ((col * (c1==SPACE)) << 8)|((stream2b & 15) << 16));\n'
    '            if (isCategory) cmC4[2].sets();\n'
    '            else cmC4[2].set((wt4cxtW1*191)+word0);\n'
    '            if ((c1==ESCAPE || utf8left) && fc!=SPACE)\n'
    '                cmC4[2].set(utf8_cx2);\n'
    '            else if (c1==ESCAPE || fc==SPACE || utf8left)\n'
    '                cmC4[2].sets();\n'
    '            else\n'
    '                cmC4[2].set((91 * 83* worcxt.Word(1) + 89 * word0));\n'
    '        }',
    'set cmC4[1..2]')

s = rep1(s,
    '        cmC4[3].set((stream3b & stream3bMask)*256 | (stream2b&stream2bMask& 255) );\n'
    '        if ( skipSeeExternal) cmC4[3].sets();\n'
    '        else cmC4[3].set(x4);',
    '        if (!fx_prune_a()) {\n'
    '            cmC4[3].set((stream3b & stream3bMask)*256 | (stream2b&stream2bMask& 255) );\n'
    '            if ( skipSeeExternal) cmC4[3].sets();\n'
    '            else cmC4[3].set(x4);\n'
    '        }',
    'set cmC4[3]')

s = rep1(s,
    '        cmC2[11].set(((words) )+((( spaces ))<< 8)+((stream2b&15)<< 16)+(((stream3bR>>3)&511)<< 21)+(U32(isParagraph)<<30));\n'
    '        cmC2[11].set(c1 + ((stream3b<< 5) & 0x1fffff00));\n'
    '        cmC2[11].set(stream2bR*16+BrFcIdx );\n'
    '        // Indirect byte with bracket context and last non repeating bit2words(2-10)\n'
    '        if (brcxt.cxt==LESSTHAN) cmC2[11].sets();\n'
    '        else cmC2[11].set(((indirectByte& 0xffff)>>8) + ((64 * stream2bR) & 0x3ffff00)+(U32(brcxt.cxt)<< 25)); // end good\n'
    '        // Byte from prvious word(0), pos if in range(255), indirect byte\n\n'
    '        if ((fccxt.cxt==FIRSTUPPER && brcxt.cxt==SQUAREOPEN) || brcxt.cxt==LESSTHAN) {\n'
    '            cmC2[11].sets();\n'
    '        } else {\n'
    '            cmC2[11].set((indirectWord0Pos )| ((indirectByte& 0xff00)<<16));// good 2,7k\n'
    '        }\n'
    '        // Byte stream of x4, msb of byte(4), 4 msb bits of byte(2,3) and full byte(1)\n'
    '        if (brcxt.cxt==LESSTHAN||isCategory) cmC2[12].sets();\n'
    '        else cmC2[12].set((x4&0x80f00000)+((x4&0x0000f0ff) << 12) );\n\n'
    '        // Paragraph or column.\n'
    '        // In Paragraph: disabled when escaped utf8, html link, math\n'
    '        // In Column: when col is max(31) use last two bytes only otherwise add above bytes\n'
    '        if (brcxt.cxt==LESSTHAN )cmC2[12].set(h+worcxt3.Word(1) *53 *79+worcxt3.Word(2) *53*47 *71);\n'
    '        else if (isParagraph==1) {\n'
    '            // word\n'
    '            if (c1==ESCAPE || fccxt.cxt==HTLINK || fccxt.cxt==CURLYOPENING || isMath|| isPre) {\n'
    '                cmC2[12].sets();\n'
    '            } else {\n'
    '                cmC2[12].set(h+worcxt.Word(1) *53 *79+worcxt.Word(3) *53*47 *71);\n'
    '            }\n'
    '        } else {\n'
    '            // Skip when html link, tag\n'
    '            if (fccxt.cxt==HTLINK || brcxt.cxt==LESSTHAN || htcxt.cxt || isCategory){\n'
    '                cmC2[12].sets();\n'
    '            }\n'
    '            //column\n'
    '            else if (col==31) {\n'
    '                cmC2[12].set(c4<<16);\n'
    '            } else {\n'
    '                cmC2[12].set(above | ((c4 &0xffff)<< 16)| (above1<< 8));\n'
    '            }\n'
    '        }',
    '        if (!fx_prune_a()) {\n'
    '            cmC2[11].set(((words) )+((( spaces ))<< 8)+((stream2b&15)<< 16)+(((stream3bR>>3)&511)<< 21)+(U32(isParagraph)<<30));\n'
    '            cmC2[11].set(c1 + ((stream3b<< 5) & 0x1fffff00));\n'
    '            cmC2[11].set(stream2bR*16+BrFcIdx );\n'
    '            if (brcxt.cxt==LESSTHAN) cmC2[11].sets();\n'
    '            else cmC2[11].set(((indirectByte& 0xffff)>>8) + ((64 * stream2bR) & 0x3ffff00)+(U32(brcxt.cxt)<< 25));\n'
    '            if ((fccxt.cxt==FIRSTUPPER && brcxt.cxt==SQUAREOPEN) || brcxt.cxt==LESSTHAN) {\n'
    '                cmC2[11].sets();\n'
    '            } else {\n'
    '                cmC2[11].set((indirectWord0Pos )| ((indirectByte& 0xff00)<<16));\n'
    '            }\n'
    '            if (brcxt.cxt==LESSTHAN||isCategory) cmC2[12].sets();\n'
    '            else cmC2[12].set((x4&0x80f00000)+((x4&0x0000f0ff) << 12) );\n'
    '            if (brcxt.cxt==LESSTHAN )cmC2[12].set(h+worcxt3.Word(1) *53 *79+worcxt3.Word(2) *53*47 *71);\n'
    '            else if (isParagraph==1) {\n'
    '                if (c1==ESCAPE || fccxt.cxt==HTLINK || fccxt.cxt==CURLYOPENING || isMath|| isPre) {\n'
    '                    cmC2[12].sets();\n'
    '                } else {\n'
    '                    cmC2[12].set(h+worcxt.Word(1) *53 *79+worcxt.Word(3) *53*47 *71);\n'
    '                }\n'
    '            } else {\n'
    '                if (fccxt.cxt==HTLINK || brcxt.cxt==LESSTHAN || htcxt.cxt || isCategory){\n'
    '                    cmC2[12].sets();\n'
    '                }\n'
    '                else if (col==31) {\n'
    '                    cmC2[12].set(c4<<16);\n'
    '                } else {\n'
    '                    cmC2[12].set(above | ((c4 &0xffff)<< 16)| (above1<< 8));\n'
    '                }\n'
    '            }\n'
    '        }',
    'set cmC2[11..12]')

s = rep1(s,
    '        cmC[3].set(((stream3bR&7)<< 10) + (stream2b&3)+fc*4+ (U32(BrFcIdx)<< 24));\n'
    '        cmC[3].set( ((linkword?linkword:(word0?word0:num_labfill()))*3301+ number0*3191));',
    '        if (!fx_prune_a()) {\n'
    '            cmC[3].set(((stream3bR&7)<< 10) + (stream2b&3)+fc*4+ (U32(BrFcIdx)<< 24));\n'
    '            cmC[3].set( ((linkword?linkword:(word0?word0:num_labfill()))*3301+ number0*3191));\n'
    '        }',
    'set cmC[3]')

s = rep1(s,
    '        U8 g=indirect2[c1]; // context from indirect\n'
    '        indirect2[buf2]=c1; // update indirect\n'
    '        cmcr[0].set(hash(indirectBrByte, w4|g));\n'
    '        //sparse indirect 2-byte contexts\n'
    '        g=indirect3[buf2<<8 | c1]; // context from indirect\n'
    '        indirect3[buf3<<8 | buf2]=c1; // update indirect\n'
    '        cmcr[0].set(hash(indirectBrByte, w4|g, colcxt.lastfc()));\n\n'
    '        //update s5bByte\n'
    '        s5bByte[((stream5b>>3)&7)]=c4&0xffffff;\n'
    '        for (int i=0; i<8; i++) {\n'
    '            U32 k=s5bByte[i];\n'
    '            cmcr[i+1].set(hash(BrFcIdx+(nestList==false?word0*191:0), k, deccode>>2));\n'
    '            cmcr[i+1].set(hash(BrFcIdx, stream5b&0x7fff, k & 0xffff));\n'
    '            cmcr[i+1].set(hash(BrFcIdx, ((stream5b&7)<<8) | (k & 0xff00ff),colcxt.lastfc()));\n'
    '        }\n'
    '        //update s2Word0\n'
    '        s2Word0[BrFcIdx*16+((stream2b>>2)&15)]=word0;\n'
    '        for (int i=0; i<4; i++) {//disable after 77.00%-89.53, 93.10-97.46% (enwik9)\n'
    '            U32 k=s2Word0[BrFcIdx*16+((stream2b>>(2*i) )&15)];\n'
    '            cmcr2[i].set(k);\n'
    '            cmcr2[i].set(k+h);\n'
    '            cmcr2[i].set(k+worcxt.Word());\n'
    '        }',
    '        if (!fx_prune_b()) {\n'
    '            U8 g=indirect2[c1];\n'
    '            indirect2[buf2]=c1;\n'
    '            cmcr[0].set(hash(indirectBrByte, w4|g));\n'
    '            g=indirect3[buf2<<8 | c1];\n'
    '            indirect3[buf3<<8 | buf2]=c1;\n'
    '            cmcr[0].set(hash(indirectBrByte, w4|g, colcxt.lastfc()));\n'
    '            s5bByte[((stream5b>>3)&7)]=c4&0xffffff;\n'
    '            for (int i=0; i<8; i++) {\n'
    '                U32 k=s5bByte[i];\n'
    '                cmcr[i+1].set(hash(BrFcIdx+(nestList==false?word0*191:0), k, deccode>>2));\n'
    '                cmcr[i+1].set(hash(BrFcIdx, stream5b&0x7fff, k & 0xffff));\n'
    '                cmcr[i+1].set(hash(BrFcIdx, ((stream5b&7)<<8) | (k & 0xff00ff),colcxt.lastfc()));\n'
    '            }\n'
    '        }\n'
    '        s2Word0[BrFcIdx*16+((stream2b>>2)&15)]=word0;\n'
    '        for (int i=0; i<4; i++) {\n'
    '            if (i > 0 && fx_prune_b()) continue;\n'
    '            U32 k=s2Word0[BrFcIdx*16+((stream2b>>(2*i) )&15)];\n'
    '            cmcr2[i].set(k);\n'
    '            cmcr2[i].set(k+h);\n'
    '            cmcr2[i].set(k+worcxt.Word());\n'
    '        }',
    'set cmcr/cmcr2')

s = rep1(s,
    '        maps2.set(deccode>>2);',
    '        if (!fx_prune_a()) maps2.set(deccode>>2);',
    'set maps2')

s = rep1(s,
    '    dcsm2.set(dsmidx[5],x.y); dcsm2.set(dsmidx[6],x.y); dcsm2.set(dsmidx[7],x.y);',
    '    if (!fx_prune_b()) { dcsm2.set(dsmidx[5],x.y); dcsm2.set(dsmidx[6],x.y); dcsm2.set(dsmidx[7],x.y); }',
    'set dcsm2')

# mix()
for pat, fn in [
    ('    FXM(FX_maps2, maps2.mix());', 'fx_prune_a'),
    ('    FXM(FX_cmC2_7, cmC2[7].mix());', 'fx_prune_a'),
    ('    FXM(FX_cmC2_8, cmC2[8].mix());', 'fx_prune_a'),
    ('    FXM(FX_cmC4_1, cmC4[1].mix());', 'fx_prune_a'),
    ('    FXM(FX_cmC4_2, cmC4[2].mix());', 'fx_prune_a'),
    ('    FXM(FX_cmC4_3, cmC4[3].mix());', 'fx_prune_a'),
    ('    FXM(FX_cmC2_11, cmC2[11].mix());', 'fx_prune_a'),
    ('    FXM(FX_cmC2_12, cmC2[12].mix());', 'fx_prune_a'),
    ('    FXM(FX_cmC_3, cmC[3].mix());', 'fx_prune_a'),
    ('    FXM(FX_cmC_5, cmC[5].mix());', 'fx_prune_a'),
    ('    FXM(FX_cmC4_6, cmC4[6].mix());', 'fx_prune_a'),
    ('    FXM(FX_cmC4_8, cmC4[8].mix());', 'fx_prune_a'),
    ('    FXM(FX_cmC2_20, cmC2[20].mix());', 'fx_prune_a'),
    ('    FXM(FX_dcsm2, dcsm2.mix());', 'fx_prune_b'),
]:
    s = rep1(s, pat, f'    if (!{fn}()) {{ {pat.lstrip()} }}', f'mix {pat[:18]}')

s = rep1(s,
    '#if PORT_CMX_MEAS\n'
    '    for (int i=0;i<9;i++) {\n'
    '        FXM((int)FX_cmcr_0 + i, cmcr[i].mix());\n'
    '    }\n'
    '    for (int i=0;i<4;i++) {\n'
    '        FXM((int)FX_cmcr2_0 + i, cmcr2[i].mix());\n'
    '    }\n'
    '#else\n'
    '    for (int i=0;i<9;i++)\n'
    '        cmcr[i].mix();\n'
    '    for (int i=0;i<4;i++)\n'
    '        cmcr2[i].mix();\n'
    '#endif',
    '#if PORT_CMX_MEAS\n'
    '    if (!fx_prune_b()) for (int i=0;i<9;i++) {\n'
    '        FXM((int)FX_cmcr_0 + i, cmcr[i].mix());\n'
    '    }\n'
    '    for (int i=0;i<4;i++) {\n'
    '        if (i > 0 && fx_prune_b()) continue;\n'
    '        FXM((int)FX_cmcr2_0 + i, cmcr2[i].mix());\n'
    '    }\n'
    '#else\n'
    '    for (int i=0;i<9;i++)\n'
    '        cmcr[i].mix();\n'
    '    for (int i=0;i<4;i++)\n'
    '        cmcr2[i].mix();\n'
    '#endif',
    'mix cmcr/cmcr2')

# pf25()
s = rep1(s,
    '    if (x.bpos==2 || x.bpos==5) {\n'
    '        for (int i=0;i<6;i++) cmC[i].pf25();\n'
    '        for (int i=0;i<1+8;i++) cmcr[i].pf25();\n'
    '        for (int i=0;i<4;i++) cmcr2[i].pf25();\n'
    '        for (int i=0;i<21;i++) cmC2[i].pf25();\n'
    '        for (int i=0;i<9;i++) cmC4[i].pf25();\n'
    '        for (int i=0;i<9;i++) cmCR[i].pf25();\n'
    '    }',
    '    if (x.bpos==2 || x.bpos==5) {\n'
    '        for (int i=0;i<6;i++) if (!(fx_prune_a() && (i==3 || i==5))) cmC[i].pf25();\n'
    '        if (!fx_prune_b()) for (int i=0;i<1+8;i++) cmcr[i].pf25();\n'
    '        for (int i=0;i<4;i++) if (!(i>0 && fx_prune_b())) cmcr2[i].pf25();\n'
    '        for (int i=0;i<21;i++) if (!(fx_prune_a() && (i==7||i==8||i==11||i==12||i==20))) cmC2[i].pf25();\n'
    '        for (int i=0;i<9;i++) if (!(fx_prune_a() && (i==1||i==2||i==3||i==6||i==8))) cmC4[i].pf25();\n'
    '        for (int i=0;i<9;i++) cmCR[i].pf25();\n'
    '    }',
    'pf25 guards')

# PredictorInit alloc + NumOutputs
s = rep1(s,
    '    alloc1(model_predictions1,num_models+64,model_predictions1_ptr,64);\n'
    '    static_assert(((num_models + 15) & -16) <= num_models + 64,\n'
    '        "the reserve behind model_predictions1 is not enough for "\n'
    '        "the 16-wide block loop (roundup16(num_models) > num_models+64).");\n'
    '    build_guards::PredTailGuard(model_predictions1, num_models, 64);',
    '    alloc1(model_predictions1,eff_num_models()+64,model_predictions1_ptr,64);\n'
    '    static_assert(((num_models_max + 15) & -16) <= num_models_max + 64,\n'
    '        "the reserve behind model_predictions1 is not enough for "\n'
    '        "the 16-wide block loop (roundup16(num_models) > num_models+64).");\n'
    '    build_guards::PredTailGuard(model_predictions1, eff_num_models(), 64);',
    'PredictorInit alloc')

s = rep1(s,
    '    return (unsigned int)fxcmv1::num_models;',
    '    return (unsigned int)fxcmv1::eff_num_models();',
    'NumOutputs')

open(p_fx, 'w').write(s)
print('PATCH_V10_PRUNE_OK')
