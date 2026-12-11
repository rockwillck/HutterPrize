# Preprocessing Opportunity Report

## 1. Post-WRT `rule_stages.h` Residual Audit on `censpruef_strom.bin`

- Post-rule pages scanned: **171,348** (elapsed 32.6s)
- **R1 Bio Sort Keys (`Last, First`)**: `97,383` hits, raw savings **`1,071,094` B**; lzma sample `331,284` -> `154,492` B (`-176,792` B)
- **R2 Link Year Prefix (`[YYYY foo|YYYY]`)**: `25,540` hits, raw savings `76,620` B
- **R2 Link Last Word (`[First Last|Last]`)**: `72,306` hits, raw savings `256,560` B
- **R2 Link First Word (`[First Last|First]`)**: `154,110` hits, raw savings `507,243` B
- **R2 Link Inflected Suffix (`T+s/es/ed/ing/'s`)**: `3,180` hits, raw savings `18,707` B
- **R2 Combined Sample (`4,000,024` -> `3,263,174` raw B)**: lzma `717,736` -> `593,156` B (**`-124,580` B**, factor `0.826`)
- **R4 Interwiki (`[[xx:...]]`)**: `36,808` multi-iw pages, `366,982` lines, `9,740,467` B raw; sample sort lzma `783,668` -> `780,552` B (**`-3,116` B**)
- **Categories**: `148,652` lines, `1,665,669` B sort-key payload
- **R3 Title in quoted/header runs (`'''...'''`/`''...''`/`==...==`)**: `25,172` hits, `188,574` B raw

## 2. Pre-WRT `enwik9` Template & Numeric Family Audit

### Recurring Page Families
- `infobox_all`: **10,131** pages, **108.64 MB** raw
- `taxobox`: **3,118** pages, **15.99 MB** raw
- `asteroids`: **41** pages, **0.43 MB** raw
- `fr_communes`: **45** pages, **0.13 MB** raw

### Top Templates
- `{{disambig}}`: `7,405` occurrences
- `{{cite book}}`: `4,790` occurrences
- `{{commons}}`: `4,068` occurrences
- `{{taxobox}}`: `4,049` occurrences (18.22 MB parent pages)
- `{{cite web}}`: `2,424` occurrences
- `{{imdb title}}`: `2,228` occurrences
- `{{imdb name}}`: `2,106` occurrences
- `{{cite journal}}`: `1,335` occurrences
- `{{infobox film}}`: `819` occurrences (7.75 MB parent pages)
- `{{infobox_band}}`: `434` occurrences (7.35 MB parent pages)
- `{{infobox_kommune}}`: `423` occurrences (1.15 MB parent pages)
- `{{infobox military conflict}}`: `355` occurrences (4.63 MB parent pages)
- `{{infobox_film}}`: `306` occurrences (1.52 MB parent pages)
- `{{infobox cvg}}`: `288` occurrences (4.13 MB parent pages)
- `{{infobox city}}`: `271` occurrences (5.12 MB parent pages)
- `{{infobox_company}}`: `265` occurrences (3.33 MB parent pages)
- `{{infobox dutch municipality 2}}`: `252` occurrences (0.49 MB parent pages)
- `{{infobox pope}}`: `247` occurrences (1.52 MB parent pages)
- `{{infobox london place}}`: `231` occurrences (1.06 MB parent pages)
- `{{infobox television}}`: `224` occurrences (5.00 MB parent pages)
- `{{listen}}`: `213` occurrences
- `{{infobox smallcity}}`: `211` occurrences (0.85 MB parent pages)
- `{{infobox_kommun}}`: `177` occurrences (0.51 MB parent pages)
- `{{infobox_university}}`: `175` occurrences (2.98 MB parent pages)
- `{{infobox german district}}`: `164` occurrences (0.53 MB parent pages)
- `{{infobox_biography}}`: `157` occurrences (2.73 MB parent pages)
- `{{infobox language}}`: `144` occurrences (3.39 MB parent pages)
- `{{infobox_protected_area_of_australia}}`: `142` occurrences (0.29 MB parent pages)
- `{{wikify}}`: `109` occurrences
- `{{infobox town de}}`: `108` occurrences (0.97 MB parent pages)

### Structured Numeric / Reference Targets
- `km_mi`: `1,442`
- `km2_sqmi`: `949`
- `m_ft`: `2,328`
- `c_f`: `501`
- `isbn`: `33,022`
- `urls`: `412,124`
- `ref_tag_bytes`: `0`

## 3. Deep Sort-Key & Link Candidate Breakdown (`mine_prepr_v2.py`)

### Category Sort Keys
- `unmatched`: `284` hits (`1,635` B raw)
- `last_comma_first`: `225` hits (`2,578` B raw)
- `first_rest_comma`: `16` hits (`233` B raw)
- `strip_the_only`: `8` hits (`91` B raw)
- `title_prefix_comma`: `1` hits (`10` B raw)

### Link Display Text Candidates (extrapolated x2 from 50% sample)
- `first_word`: `161,492` hits (`521,730` B raw)
- `last_word`: `73,966` hits (`263,226` B raw)
- `year_4`: `24,896` hits (`74,688` B raw)
- `drop_last_word`: `24,436` hits (`128,768` B raw)
- `strip_The`: `854` hits (`7,912` B raw)

## 3. Deep Sort-Key & Link Candidate Breakdown (`mine_prepr_v2.py`)

### Category Sort Keys
- `last_comma_first`: `97,386` hits (`1,071,117` B raw)
- `unmatched`: `45,929` hits (`417,920` B raw)
- `first_rest_comma`: `4,218` hits (`62,568` B raw)
- `strip_the_only`: `899` hits (`8,248` B raw)
- `already_M`: `415` hits (`0` B raw)
- `title_prefix_comma`: `182` hits (`2,244` B raw)
- `strip_the_comma`: `30` hits (`841` B raw)
- `low_title`: `8` hits (`29` B raw)

### Link Display Text Candidates (extrapolated x2 from 50% sample)
- `first_word`: `161,492` hits (`521,730` B raw)
- `last_word`: `73,966` hits (`263,226` B raw)
- `year_4`: `24,896` hits (`74,688` B raw)
- `drop_last_word`: `24,436` hits (`128,768` B raw)
- `strip_The`: `854` hits (`7,912` B raw)
