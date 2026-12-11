#!/usr/bin/env python3
"""Acquire a pinned official Open Food Facts snapshot and prepare candy data.

Python 3.11+; install the pinned packages in requirements.txt.
Run: python candy_data_cleaning.py --source-dir source --output-dir output
The full upstream Parquet is about 8 GB. An extracted, hash-verified source
subset is supplied in the project ZIP, so normal reruns need no network.
"""
from __future__ import annotations

import argparse
import collections
import concurrent.futures
import csv
import datetime as dt
import gzip
import hashlib
import html
import importlib.metadata
import io
import json
import math
import os
from pathlib import Path
import re
import shutil
import sys
import time
import unicodedata

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import requests

REVISION = '2e68a81e01a006b222e1da0b77feb74d74e8bcbf'
UPSTREAM_SHA256 = '3df310a9c503b205dc523d56549821c1d4434ad7c887ad810777778ef2555027'
UPSTREAM_BYTES = 8048753491
UPSTREAM_URL = f'https://huggingface.co/datasets/openfoodfacts/product-database/resolve/{REVISION}/food.parquet'
TAXONOMY_URL = 'https://static.openfoodfacts.org/data/taxonomies/categories.json'
SEED = 42
CLASSES = ['Gummy', 'Chocolate', 'Caramel', 'Chewing Gum']
FIELDS = ['code','product_name','generic_name','brands','categories','categories_tags',
          'ingredients_text','ingredients_tags','ingredients_original_tags','ingredients',
          'ingredients_n','known_ingredients_n','unknown_ingredients_n','lang',
          'nutriments','nutrition_data_per','product_quantity_unit','quantity',
          'states_tags','data_quality_errors_tags','data_quality_warnings_tags',
          'allergens_tags','traces_tags','labels_tags','countries_tags','rev',
          'last_modified_t','last_updated_t','obsolete','completeness']


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda:f.read(8*1024*1024), b''):
            h.update(b)
    return h.hexdigest()


def dump_json(path, obj):
    Path(path).write_text(json.dumps(obj, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False)+'\n')


def source_safe(value):
    """Losslessly encode rare upstream inf/NaN floats in standards-valid JSON."""
    if isinstance(value,float) and not math.isfinite(value):return {'__off_nonfinite__':str(value)}
    if isinstance(value,dict):return {k:source_safe(v) for k,v in value.items()}
    if isinstance(value,list):return [source_safe(v) for v in value]
    return value


def source_hook(value):
    if set(value)=={'__off_nonfinite__'}:return float(value['__off_nonfinite__'])
    return value


def download(url, path, expected_sha=None):
    """Atomic, streamed download. Content hash locks the 8 GB source snapshot."""
    path = Path(path)
    if path.exists() and (not expected_sha or sha256(path)==expected_sha):
        return
    tmp = path.with_suffix(path.suffix+'.part')
    start = time.monotonic()
    with requests.get(url, stream=True, timeout=(30,120),
                      headers={'User-Agent':'CandyDatasetAcademic/1.0 (OpenAI educational research)'}) as r:
        r.raise_for_status()
        h = hashlib.sha256(); count=0; last=0
        with open(tmp,'wb') as f:
            for chunk in r.iter_content(8*1024*1024):
                f.write(chunk);h.update(chunk);count+=len(chunk)
                if count-last >= 256*1024*1024:
                    print(f'Downloaded {count/1e9:.2f} GB in {time.monotonic()-start:.0f}s',flush=True);last=count
    if expected_sha and h.hexdigest()!=expected_sha:
        raise ValueError(f'Upstream checksum mismatch: {h.hexdigest()}')
    tmp.replace(path)


def norm(text):
    text = html.unescape(re.sub(r'<[^>]+>', ' ', str(text or '')))
    text = ''.join(c for c in unicodedata.normalize('NFKD',text.casefold()) if not unicodedata.combining(c))
    return re.sub(r'\s+', ' ', text.replace('_',' ')).strip()


def acquire(source):
    """Project all relevant source fields from every row of a fixed official export.

    Inclusion here is deliberately broad. It is only a retrieval screen, never
    a target assignment. All confectioneries/chocolates plus category variants
    mentioning caramel, toffee, gummy or chewing gum are preserved for cleaning.
    """
    source.mkdir(parents=True,exist_ok=True)
    subset=source/'candy_candidates.jsonl.gz'; manifest=source/'source_manifest.json'
    if subset.exists() and manifest.exists():
        m=json.loads(manifest.read_text())
        for name,h in m['local_sha256'].items():
            if sha256(source/name)!=h:raise ValueError('Source archive checksum mismatch: '+name)
        return m
    full=source/'food.parquet'
    download(UPSTREAM_URL,full,UPSTREAM_SHA256)
    taxonomy=source/'categories_taxonomy.json'
    download(TAXONOMY_URL,taxonomy)
    pf=pq.ParquetFile(full)
    seen=0;retained=0;counts=collections.Counter()
    with open(subset,'wb') as raw:
        with gzip.GzipFile(fileobj=raw,mode='wb',mtime=0,filename='') as gz:
            for batch in pf.iter_batches(batch_size=4096,columns=FIELDS):
                # Apply the broad category screen before converting expensive
                # nested nutrition and ingredient columns into Python objects.
                positions=[]
                for i,tags in enumerate(batch.column(FIELDS.index('categories_tags')).to_pylist()):
                    tags=tags or []
                    if (set(tags)&{'en:confectioneries','en:chocolates','en:chocolate-candies','en:candies','en:chewing-gums','en:gummi-candies','en:caramels'}
                        or any(re.search(r'caramel|karamell|toffee|gumm|chewing-gum|bubble-gum',t) for t in tags)):
                        positions.append(i)
                for i,row in zip(positions,batch.take(pa.array(positions,type=pa.int32())).to_pylist()):
                    row['_source_row']=seen+i
                    gz.write((json.dumps(source_safe(row),ensure_ascii=False,separators=(',',':'),allow_nan=False)+'\n').encode())
                    retained+=1
                    for k in ['en:caramels','en:gummi-candies','en:chocolates','en:chewing-gums']:
                        if k in (row.get('categories_tags') or []):counts[k]+=1
                seen+=batch.num_rows
                if seen%262144==0:print(f'Screened {seen:,}; retrieved {retained:,} candy candidates',flush=True)
    m={'source':'Open Food Facts official Hugging Face product-database, food split',
       'upstream_url':UPSTREAM_URL,'revision':REVISION,'upstream_sha256':UPSTREAM_SHA256,
       'upstream_bytes':UPSTREAM_BYTES,'access_date_utc':dt.datetime.now(dt.timezone.utc).isoformat(),
       'upstream_rows_examined':seen,'broad_candidates_retrieved':retained,
       'initial_exact_root_tag_counts':dict(counts),'fields':FIELDS,
       'taxonomy_url':TAXONOMY_URL,'taxonomy_note':'Live official taxonomy cached and hash-locked at acquisition.',
       'source_encoding_note':'Nonfinite upstream floats are losslessly encoded as {__off_nonfinite__: string} and decoded before cleaning.',
       'local_sha256':{subset.name:sha256(subset),taxonomy.name:sha256(taxonomy)}}
    dump_json(manifest,m)
    return m


NUTRIENT_MAP = {'energy_kcal_100g':'energy-kcal','fat_100g':'fat',
 'saturated_fat_100g':'saturated-fat','carbohydrates_100g':'carbohydrates',
 'sugars_100g':'sugars','fiber_100g':'fiber','proteins_100g':'proteins','salt_100g':'salt'}
PATTERNS = {
 'cocoa':r'\b(cocoa\w*|cacao\w*|kakao\w*|chocolat\w*|chocolad\w*|schokolad\w*|cioccolat\w*|cokolad\w*)\b',
 'milk':r'\b(milk\w*|lait\w*|latte|lattic\w*|leche|leite|melk\w*|milch\w*|whey\w*|lactos\w*|laktos\w*|casein\w*|caseinat\w*|butter\w*|beurre|burro|mantequilla|manteiga|cream|creme|panna|sahne|molke\w*|boter|roompoeder|mleko|mleka|mlecz\w*)\b',
 'gelatin':r'\b(gelatin\w*|gelatine\w*|gelatina\w*|zelatyn\w*)\b',
 'pectin':r'\b(pectin\w*|pektin\w*|e\s*440[a-b]?)\b',
 'citric_acid':r'\b(citric acid|acide citrique|acido citrico|(?:citronen|zitronen)s[aau]+re|citroenzuur|kwas cytrynowy|e\s*330)\b',
 'corn_syrup':r'\b(corn syrup|maize syrup|sirop de (?:glucose (?:de |a base de ))?mais|jarabe de (?:glucosa de )?maiz|sciroppo di (?:glucosio (?:di |da ))?mais|mais(?:glukose|glucose)?sirup|glucose syrup \(corn\)|glucose syrup from corn|maissiroop|siroop van mais)\b',
 'palm_oil':r'\b(palm(?: oil| fat| kernel|olein|oel|ol|fett|olie)\w*|palm|huile de palme|graisse de palme|huiles? de palmiste|olio (?:vegetale )?di palma|aceite (?:vegetal )?de palma|oleo de palma|palmiste)\b',
 'peanuts':r'\b(peanut\w*|groundnut\w*|arachid\w*|cacahu[eoa]t\w*|mani|amendoim|erdn[uus]+\w*|pinda\w*|orzeszki ziemne)\b',
}
BINARIES=['contains_'+k for k in PATTERNS]
NUMERICS=list(NUTRIENT_MAP)
PREDICTORS=NUMERICS+BINARIES
SUPPORTED_LANGS={'en','fr','de','es','it','pt','nl','pl'}
CANONICAL = {
 'cocoa':r'^en:(?:cocoa(?:$|-)|chocolate(?:$|-)|dark-chocolate|milk-chocolate|white-chocolate)',
 'milk':r'^en:(?:milk(?:$|-)|whole-milk|skimmed-milk|semi-skimmed-milk|dried-milk|whey(?:$|-)|lactose$|casein|butter$|butterfat$|cream$|milkfat$|anhydrous-milk-fat|condensed-milk)',
 'gelatin':r'^en:(?:gelatin|gelatine)(?:$|-)',
 'pectin':r'^en:(?:pectin|pectins|e440)(?:$|-)',
 'citric_acid':r'^en:(?:citric-acid|e330)$',
 'corn_syrup':r'^en:(?:corn-syrup|maize-syrup|high-fructose-corn-syrup)(?:$|-)',
 'palm_oil':r'^en:(?:palm-oil|palm-fat|palm-kernel-oil|palm-kernel-fat|palm-olein)(?:$|-)',
 'peanuts':r'^en:(?:peanut|peanuts|peanut-butter|peanut-oil|groundnut)(?:$|-)',
}
TRACE_SPLIT=r'(?:may contain|may also contain|traces? of|peut contenir|peuvent contenir|traces?(?:\s+(?:eventuelles?|possibles?))?\s+(?:de|d[’\x27])|presence eventuelle|kann spuren|spuren von|kann .*enthalten|puo contenere|potrebbe contenere|tracce di|puede contener|trazas de|pode conter|vestigios de|kan sporen|sporen van|kan .*bevatten|moze zawierac|allergy advice|allergy information)'
WRONG_CATEGORIES={'en:beverages','en:spreads','en:desserts','en:biscuits','en:cakes',
 'en:ice-creams-and-sorbets','en:breakfast-cereals','en:food-supplements',
 'en:dietary-supplements','en:meals','en:sauces','en:caramel-spreads','en:liquid-caramel',
 'en:marshmallows','en:lollipops','en:chewing-gum-filled-lollipops','en:popcorn'}
ASSORTMENT=r'\b(assort\w*|selection|variety|mischung|melange|mixte|mixed candies|candy mix|party mix|celebrations)\b'
CARAMEL_NAME=r'\b(caramel|caramels|karamell\w*|toffees?|toffis?)\b'
GUM_BASE=r'\b(gum base|gum-base|chewing gum base|gomme base|gomme de base|goma base|base de goma|base per gomma|kaumasse|kaugrundmasse|gomma base|bas de gomme|chicle)\b'
SUGARS=r'\b(sugar\w*|sucre\w*|zucker\w*|zuccher\w*|azucar\w*|acucar\w*|suiker\w*|sukker\w*|glucos\w*|glukos\w*|saccharos\w*|sucros\w*|sirop|syrup|sirup|sirap|jarabe|xarope)\b'


def translated(values, main_lang='en'):
    values=values or []
    if isinstance(values,str):return values,main_lang
    for lang in ['en','main',main_lang,'fr','de','es','it','pt','nl','pl']:
        for x in values:
            if x.get('lang')==lang and x.get('text'):
                return x['text'],main_lang if lang=='main' else lang
    return ((values[0].get('text') or '', values[0].get('lang') or main_lang) if values else ('',main_lang))


def hierarchy(tags,taxonomy):
    result=set(tags or []);stack=list(result)
    while stack:
        for parent in taxonomy.get(stack.pop(),{}).get('parents',[]):
            if parent not in result:result.add(parent);stack.append(parent)
    return result


def ingredient_features(row):
    raw,lang=translated(row.get('ingredients_text'),row.get('lang') or 'xx')
    text=norm(raw)
    body=re.split(TRACE_SPLIT,text,maxsplit=1)[0].strip(' ,.;')
    tags=set(row.get('ingredients_tags') or [])
    # Presence must be corroborated in the actual ingredient body. This prevents
    # a parser's accidental inclusion of a precautionary trace statement.
    structured=[]
    try:parsed=json.loads(row.get('ingredients') or '[]')
    except (ValueError,TypeError):parsed=[]
    def walk(items):
        for x in items or []:
            structured.append(x)
            walk(x.get('ingredients'))
    walk(parsed)
    known=row.get('known_ingredients_n') or 0
    unknown=row.get('unknown_ingredients_n')
    total=row.get('ingredients_n') or 0
    known_ratio=known/max(1,known+(unknown or 0))
    # A reliable absence is an operational label-list absence, not a laboratory
    # assay. Require supported text, a complete-state flag and no unknown ingredients.
    reliable=(lang in SUPPORTED_LANGS and len(body)>=30 and total>=3 and unknown is not None
              and known_ratio>=1 and unknown==0 and 'en:ingredients-completed' in (row.get('states_tags') or [])
              and all(body.count(a)==body.count(b) for a,b in [('(',')'),('[',']'),('{','}')])
              and not re.search(r'\.\.\.|…|ingredients? (?:unknown|unavailable)|incomplete|a completer',body))
    result={}
    for key,pattern in PATTERNS.items():
        searchbody=body
        if key=='milk':
            # Plant butters/creams must not create milk positives.
            searchbody=re.sub(r'\b(?:cocoa|cacao|kakao|peanut|shea|coconut|almond|cashew)\s+(?:butter|cream)\b','',searchbody)
            searchbody=re.sub(r'\b(?:beurre de (?:cacao|cacahuete|karite)|burro di cacao|manteca de cacao|creme de coco|creme of tartar|cream of tartar)\b','',searchbody)
            searchbody=re.sub(r'\b(?:almond|oat|soy|soya|rice|coconut|cashew|plant|hazelnut)[ -]+milk\b','',searchbody)
            searchbody=re.sub(r'\b(?:lait|latte|leche|leite) (?:de |di |d[’\x27])(?:amande\w*|avoine|soja|soia|mandorla\w*|almendra\w*|coco|riso|arroz)\b','',searchbody)
            searchbody=re.sub(r'\b(?:milchsaure\w*|melkzuur\w*|melkesyre\w*|melksyre\w*)\b','',searchbody)
            searchbody=re.sub(r'\b(?:(?:natural|artificial)\s+)?butter[ -](?:flavou?r|aroma)\w*\b','',searchbody)
        searchbody=re.sub(r'\b(?:milk|gelatin|gelatine|palm oil|peanut|cocoa)[ -]free\b','',searchbody)
        text_positive=bool(re.search(pattern,searchbody))
        canonical=bool(any(re.search(CANONICAL[key],t) for t in tags))
        # Canonical taxonomy evidence is sufficient only when there is actual
        # ingredient text; an empty/traces-only list cannot supply presence.
        value=1 if len(body)>=10 and (text_positive or (canonical and reliable)) else (0 if reliable else None)
        if value==0 and key=='corn_syrup':
            # Glucose syrup is not necessarily corn syrup (often wheat-derived).
            if re.search(r'glucose|glucosa|glucosio|glukose|glucose-fructose',body):value=None
        if value==0 and key=='palm_oil' and re.search(r'vegetable (?:oil|fat)|huile[s]? vegetale|graisse[s]? vegetale|oli[o]? vegetal|aceite vegetal|pflanzliche[srn]? (?:fett|ol)',body):
            # Unspecified vegetable fats may be palm-derived.
            if not re.search(r'sunflower|tournesol|girasol|rapeseed|colza|coconut|coprah|coco|shea|karite|soja|soy|cocoa|cacao',body):value=None
        result['contains_'+key]=value
    return result,body,lang,reliable,parsed


def classify(row,tags,feat,body,name,parsed):
    generic,_=translated(row.get('generic_name'),row.get('lang') or 'xx')
    # A source-provided generic description can establish the candy form when
    # a marketing/brand product name alone cannot (e.g. Magnificat).
    name=norm(name+' '+generic)
    if row.get('obsolete'):return None,'obsolete product'
    if not re.fullmatch(r'\d{8}|\d{12,14}',str(row.get('code') or '')):return None,'missing or unsupported barcode'
    if not name or len(body)<30 or not tags:return None,'missing essential name, category or ingredient evidence'
    if body.rstrip().endswith(('(','[')):
        return None,'truncated ingredient list prevents classification verification'
    labels=set(row.get('labels_tags') or [])
    if ('en:vegan' in labels and (feat['contains_milk']==1 or feat['contains_gelatin']==1)) or ('en:vegetarian' in labels and feat['contains_gelatin']==1):
        return None,'contradictory ingredient and vegan/vegetarian label evidence'
    if labels&{'en:no-palm-oil','en:palm-oil-free'} and feat['contains_palm_oil']==1:return None,'contradictory palm ingredient and palm-free label'
    if tags&WRONG_CATEGORIES:return None,'non-candy, supplement or excluded food category'
    if any('supplement' in t for t in tags):return None,'supplement category'
    if re.search(ASSORTMENT,name) or any('assorted' in t for t in tags):return None,'assortment or mixed confectionery'
    signals={
      'Gummy':'en:gummi-candies' in tags,
      'Chocolate':bool(tags&{'en:chocolates','en:chocolate-candies'}),
      'Caramel':'en:caramels' in tags,
      'Chewing Gum':'en:chewing-gums' in tags,
    }
    # Broader official category branches allow conservatively corroborated
    # caramel/toffee records even where the narrow caramel tag is missing.
    caramel_name=bool(re.search(CARAMEL_NAME,name))
    if (not any(signals.values()) and tags&{'en:candies','en:confectioneries'}
        and caramel_name and re.search(SUGARS,body) and feat['contains_milk']==1):
        signals['Caramel']=True
    if sum(signals.values())>1:return None,'overlapping target category branches'
    if not any(signals.values()):return None,'outside verified target branches'
    cls=next(k for k,v in signals.items() if v)
    if cls!='Caramel' and caramel_name:return None,'caramel combination or competing caramel identity'
    if cls in {'Gummy','Caramel','Chewing Gum'} and feat['contains_cocoa']==1:return None,'cocoa/chocolate combination'
    if cls=='Gummy':
        if not (feat['contains_gelatin']==1 or feat['contains_pectin']==1):return None,'gummy lacks verified gelatin or pectin'
        if re.search(r'marshmallow|guimauve|licorice|liquorice|reglisse|lakritz|fruit leather',name):return None,'gummy subtype outside requested scope'
        if re.search(r'hi[ -]?chew|starburst|maoam',name) and not re.search(r'gumm|gelifie',name):
            return None,'fruit-chew product identity rather than clearly gummy candy'
    elif cls=='Chocolate':
        if feat['contains_cocoa']!=1:return None,'chocolate lacks confirmed cocoa ingredient'
        if tags&{'en:filled-chocolates','en:caramel-chocolates'}:return None,'filled or caramel chocolate'
        if feat['contains_gelatin']==1 or re.search(r'\b(caramel|karamell|toffee|gummy|gummi|gelifie|gum base)\b',body):return None,'chocolate contains competing candy component'
        # Use the solid-chocolate hierarchy. Generic chocolate-coated candy
        # labels without that hierarchy are too uncertain about predominance.
        if 'en:chocolates' not in tags:return None,'chocolate-coated confection not established as primarily chocolate'
        if re.search(r'\b(wafer|biscuit|cookie|nougat|nougatine|marshmallow|fourre|filled|gefullt)\b',name):return None,'filled chocolate or biscuit combination'
        if re.search(r'filled|fourr|gefull|rellen|ripien',name+' '+' '.join(tags)):
            return None,'filled chocolate evidence in name or category variant'
        if re.search(r'\b(wheat flour|farine de ble|farina di frumento|weizenmehl|kadayif|wafer|biscuit|cookie)\b',body):
            return None,'chocolate with flour/biscuit or pastry ingredients'
        first=parsed[0] if parsed else {}
        first_id=first.get('id','');first_text=norm(first.get('text',''))
        if re.search(r'peanut|hazelnut|almond|pistachio|cashew|walnut|nut$',first_id) or re.match(r'(?:peanut|cacahuete|almond|hazelnut|pistachio|cashew)',first_text):
            return None,'nuts precede chocolate ingredients; chocolate predominance uncertain'
    elif cls=='Caramel':
        specific=bool(tags&{'en:soft-caramel-candy','en:salted-butter-caramels'})
        candy_context='en:caramels' in tags and 'en:candies' in tags
        if not (caramel_name or specific or candy_context):return None,'generic caramel category not corroborated by product identity'
        if not re.search(SUGARS,body):return None,'caramel lacks declared sugar or syrup'
        if feat['contains_gelatin']==1 or re.search(GUM_BASE,body):return None,'caramel with gummy or gum component'
        if re.search(r'\b(sauce|topping|spread|sirop|syrup|coulis|dessert|popcorn|pop corn|fudge|biscuit|wafer|bonbon dur aux fruits|pops?|lollipops?|sucette\w*|taffy|nougat|turron|beignets?|crepes?|meringues?|cold foam|tartiner|cheesecake)\b',name):return None,'caramel sauce, fudge, mixed confection or other excluded format'
        if re.search(r'chocolat|cocoa|kakao',name) and not re.search(r'chocolat|cocoa|kakao',norm(row.get('brands'))):return None,'caramel product name indicates chocolate combination'
        if feat['contains_peanuts']==1 or re.search(r'\b(corn meal|cornmeal|popcorn|nougat|brittle|nougatine)\b',body):return None,'caramel combined with nuts, brittle or grain confectionery'
        if re.search(r'\b(menthol|menthe|menta|mint\w*|peppermint|spearmint|eucalyptus|plantes|fruit\w*|fresa|limon|lemon|naranja|orange|strawberry|cafe|coffee|macchiato|apple|pomme\w*|pear|cherry|raspberry|myrtille|griott\w*|guava|banana\w*|coconut|cocco|licorice|liquorice|lakritz|lakris|nut|nuts|almond\w*|pecan\w*|cashew\w*|pistac\w*|pine|pinones|pumpkin|gingerbread|snickerdoodle|bourbon|rose|peppercorn|pretzels?|eclairs?|epices)\b',name):return None,'flavoured or nut candy outside plain caramel scope'
        solid_prefix=body[:180]
        if not ('en:soft-caramel-candy' in tags or candy_context or re.search(r'\b(caramels|karamellen|toffees?|bonbons?|candies|candy|chews?|chewy|tendres?|durs?|mou|mous)\b',name)
                or re.search(r'caramels.*(?:sachet|boite|carre)|(?:bonbons|caramels) (?:mous|tendres)',solid_prefix)):
            return None,'caramel physical candy format not established'
        if feat['contains_milk']!=1:return None,'caramel lacks corroborating dairy ingredient evidence'
        if re.search(r'\b(garlic|ail|persil|parsley|ciboulette|almendra|cashews?|pistacchio|lakrisekstrakt)\b',body):return None,'caramel ingredients indicate savory, nut or licorice product'
    else:
        if not (re.search(GUM_BASE,body) or any('gum-base' in t for t in (row.get('ingredients_tags') or []))):return None,'chewing gum lacks verified gum base'
        if re.search(r'\b(lollipop|sucette|sucker|chocolate|caramel)\b',name):return None,'gum combination product'
    return cls,'accepted classification'


def numeric_features(row):
    n={x['name']:x for x in row.get('nutriments') or []}
    vals={k:(n.get(v,{}) or {}).get('100g') for k,v in NUTRIENT_MAP.items()}
    flags=[]
    kj=n.get('energy-kj',{}).get('100g')
    if vals['energy_kcal_100g'] is None and kj is not None:
        vals['energy_kcal_100g']=kj/4.184;flags.append('energy converted from kJ/4.184')
    sodium=n.get('sodium',{}).get('100g')
    if vals['salt_100g'] is None and sodium is not None:
        vals['salt_100g']=sodium*2.5;flags.append('salt converted from sodium*2.5')
    for k,v in vals.items():
        if v is not None:
            if not isinstance(v,(int,float)) or not math.isfinite(v) or v<0 or v>(900 if k=='energy_kcal_100g' else 100):
                vals[k]=None;flags.append(k+' impossible -> missing')
    def both(a,b):return vals[a] is not None and vals[b] is not None
    if both('sugars_100g','carbohydrates_100g') and vals['sugars_100g']>vals['carbohydrates_100g']+1:
        vals['sugars_100g']=None;flags.append('sugars exceed carbohydrate -> sugars missing')
    if both('saturated_fat_100g','fat_100g') and vals['saturated_fat_100g']>vals['fat_100g']+0.5:
        vals['saturated_fat_100g']=None;flags.append('saturates exceed fat -> saturates missing')
    if vals['energy_kcal_100g'] is not None and kj is not None and abs(kj/4.184-vals['energy_kcal_100g'])>max(10,0.05*vals['energy_kcal_100g']):
        vals['energy_kcal_100g']=None;flags.append('inconsistent kJ/kcal -> energy missing')
    if sodium is not None and vals['salt_100g'] is not None and abs(2.5*sodium-vals['salt_100g'])>max(.05,.1*vals['salt_100g']):
        vals['salt_100g']=None;flags.append('inconsistent salt/sodium -> salt missing')
    macros=[vals[k] for k in ['fat_100g','carbohydrates_100g','proteins_100g']]
    if all(x is not None for x in macros) and sum(macros)>105:
        for k in ['fat_100g','carbohydrates_100g','proteins_100g']:vals[k]=None
        flags.append('macro mass sum >105g -> affected fields missing')
    lower_parts=[vals[k] for k in ['fat_100g','proteins_100g','sugars_100g']]
    if vals['energy_kcal_100g'] is not None and all(x is not None for x in lower_parts):
        lower=7*lower_parts[0]+3*lower_parts[1]+3*lower_parts[2]
        if vals['energy_kcal_100g']+20<lower:
            vals['energy_kcal_100g']=None;flags.append('energy grossly below fat/protein/sugar lower bound -> energy missing')
    # The upstream _100g fields are normalized, even if the source label uses
    # mg or serving units. Never rescale them a second time.
    return vals,flags


def clean_name(name):
    name=norm(name)
    name=re.sub(r'\b\d+(?:[.,]\d+)?\s*(?:kg|g|mg|oz|lb|ml|cl|pieces|pcs|stuck|pack|packs)\b',' ',name)
    return re.sub(r'[^a-z0-9%]+',' ',name).strip()


def write_csv(df,path):
    df.to_csv(path,index=False,na_rep='',float_format='%.6g',lineterminator='\n')


def build(source,out,manifest):
    out.mkdir(parents=True,exist_ok=True)
    taxonomy=json.loads((source/'categories_taxonomy.json').read_text())
    counts=collections.Counter();rejects=[];accepted=[];metadata={};changes=[]
    reviews_path=source/'manual_audit_reviews.json'
    reviews=json.loads(reviews_path.read_text()) if reviews_path.exists() else {}
    manual_exclude={k for k,v in reviews.items() if v.get('verdict')=='exclude'}
    with gzip.open(source/'candy_candidates.jsonl.gz','rt',encoding='utf-8') as f:
        for line in f:
            row=json.loads(line,object_hook=source_hook);counts['broad_candidates']+=1
            code=str(row.get('code') or '')
            name,_=translated(row.get('product_name'),row.get('lang') or 'xx')
            tags=hierarchy(row.get('categories_tags'),taxonomy)
            feat,body,lang,reliable,parsed=ingredient_features(row)
            cls,reason=classify(row,tags,feat,body,norm(name),parsed)
            if cls is None:
                counts['classification_rejected']+=1;rejects.append((code,'classification',reason,''));continue
            counts['classified_'+cls]+=1
            if code in manual_exclude:
                counts['manual_exclusions']+=1;rejects.append((code,'manual audit',reviews[code]['note'],cls));continue
            if row.get('product_quantity_unit') in {'ml','l','cl'}:
                counts['liquid_unit_rejected']+=1;rejects.append((code,'nutrition','liquid mass basis not established',cls));continue
            nums,flags=numeric_features(row)
            for flag in flags:changes.append((code,cls,flag))
            nn=sum(v is not None for v in nums.values());bn=sum(v is not None for v in feat.values())
            if nn<5:
                counts['insufficient_predictors']+=1;rejects.append((code,'completeness',f'{nn} nutrition values; need >=5 of 8',cls));continue
            item={'barcode':code,'source_url':'https://world.openfoodfacts.org/product/'+code,
                  'source_snapshot':REVISION,'candy_type':cls,**nums,**feat}
            item['_quality']=nn+bn;item['_modified']=row.get('last_modified_t') or 0
            item['_namekey']=clean_name(name);item['_brandkey']=clean_name(row.get('brands'))
            item['_ingredientskey']=re.sub(r'[^a-z0-9]+','',body)
            item['_canonical_gtin']=code.lstrip('0')
            item['_nutritionkey']='|'.join('' if nums[k] is None else f'{nums[k]:.2f}' for k in NUMERICS)
            accepted.append(item)
            metadata[code]={'barcode':code,'candy_type':cls,'product_name':name,'brands':row.get('brands'),
              'generic_description':translated(row.get('generic_name'),row.get('lang') or 'xx')[0],
              'original_category_tags':row.get('categories_tags'),'expanded_category_tags':sorted(tags),
              'ingredient_text_selected':body,'ingredient_language':lang,'reliable_absence_list':reliable,
              'ingredients_tags':row.get('ingredients_tags'),'countries_tags':row.get('countries_tags'),
              'last_modified_t':row.get('last_modified_t'),'source_rev':row.get('rev'),
              'source_row':row.get('_source_row'),'nutrition_data_per':row.get('nutrition_data_per'),
              'nutrition_flags':flags,'quality_errors':row.get('data_quality_errors_tags'),
              'quality_warnings':row.get('data_quality_warnings_tags'),
              'allergens_tags':row.get('allergens_tags'),'traces_tags':row.get('traces_tags'),
              'source_url':item['source_url']}
    df=pd.DataFrame(accepted)
    if df.empty:raise ValueError('No qualifying products')
    # Prefer richer/latest records in duplicate clusters; barcode breaks ties.
    df=df.sort_values(['_quality','_modified','barcode'],ascending=[False,False,True],kind='mergesort')
    duplicate_logs=[]
    keep=[];seen_codes=set();seen_gtin=set();seen_names={}
    for idx,r in df.iterrows():
        why=None;canonical=None
        if r.barcode in seen_codes:why='duplicate barcode';canonical=r.barcode
        elif r._canonical_gtin in seen_gtin:why='equivalent zero-padded GTIN';canonical=next(x['barcode'] for group in seen_names.values() for x in group if x['_canonical_gtin']==r._canonical_gtin)
        key=(r._brandkey,r._namekey)
        if why is None and all(key):
            for old in seen_names.get(key,[]):
                if r._ingredientskey==old['_ingredientskey'] or r._nutritionkey==old['_nutritionkey']:
                    why='same brand/name and identical normalized ingredients or rounded nutrition';canonical=old['barcode'];break
        if why:
            counts['duplicates_removed']+=1;duplicate_logs.append((r.barcode,canonical,why,r.candy_type));continue
        keep.append(idx);seen_codes.add(r.barcode);seen_gtin.add(r._canonical_gtin)
        seen_names.setdefault(key,[]).append(r.to_dict())
    df=df.loc[keep].sort_values('barcode',kind='mergesort')
    available=df.candy_type.value_counts().to_dict()
    # Keep exactly 250 per class when feasible. Otherwise keep every class's
    # defensible records up to 250, and clearly report the shortfall.
    selected=[]
    for cls in CLASSES:
        group=df[df.candy_type==cls]
        # Prefer the most complete products, sampling uniformly with seed 42
        # within the boundary completeness tier. Same rule for all four classes.
        needed=min(250,len(group));chosen=[]
        for score in sorted(group._quality.unique(),reverse=True):
            tier=group[group._quality==score]
            take=min(needed,len(tier))
            if take:chosen.append(tier.sample(n=take,random_state=SEED))
            needed-=take
            if needed==0:break
        if chosen:selected.append(pd.concat(chosen))
    final=pd.concat(selected).sort_values(['candy_type','barcode'],kind='mergesort')
    final=final[['barcode','source_url','source_snapshot','candy_type']+PREDICTORS].copy()
    for k in BINARIES:final[k]=final[k].astype('Int64')
    validate(final)
    write_csv(final,out/'candy_classification_clean.csv')
    # Profile the exact six-significant-digit values users will read, so unique
    # counts and distributions are about the exported CSV rather than raw floats.
    final=pd.read_csv(out/'candy_classification_clean.csv',dtype={'barcode':str})
    for k in BINARIES:final[k]=final[k].astype('Int64')
    validate(final)
    write_csv(pd.DataFrame(rejects,columns=['barcode','stage','reason','candidate_class']),out/'rejections.csv')
    write_csv(pd.DataFrame(duplicate_logs,columns=['barcode_removed','barcode_retained','reason','candy_type']),out/'duplicate_resolution.csv')
    write_csv(pd.DataFrame(changes,columns=['barcode','candy_type','action']),out/'nutrition_cleaning_actions.csv')
    selected_meta=[metadata[c] for c in final.barcode]
    with open(out/'qualifying_pool_metadata.jsonl','w') as f:
        for code in df.barcode:f.write(json.dumps(metadata[code],ensure_ascii=False,sort_keys=True)+'\n')
    with open(out/'selected_source_metadata.jsonl','w') as f:
        for r in selected_meta:f.write(json.dumps(r,ensure_ascii=False,sort_keys=True)+'\n')
    audit=final.groupby('candy_type',sort=True,group_keys=False).sample(n=10,random_state=SEED).sort_values(['candy_type','barcode'])
    audit_rows=[]
    for _,r in audit.iterrows():
        meta=metadata[r.barcode];review=reviews.get(r.barcode,{})
        audit_rows.append({**meta,'audit_seed':SEED,'audit_verdict':review.get('verdict','pending'),
                           'audit_note':review.get('note','Pending independent review of category/name/ingredient evidence.')})
    dump_json(out/'manual_audit_sample.json',audit_rows)
    write_csv(pd.DataFrame([{k:(json.dumps(v,ensure_ascii=False) if isinstance(v,(list,dict)) else v)
                            for k,v in r.items()} for r in audit_rows]),out/'manual_audit.csv')
    stats=[]
    for k in PREDICTORS:
        s=final[k].astype(float)
        d={'predictor':k,'nonmissing_n':int(s.notna().sum()),'nonmissing_pct':round(100*s.notna().mean(),2),
           'missing_pct':round(100*s.isna().mean(),2),'unique_nonmissing':int(s.nunique()),
           'mean':float(s.mean()) if s.notna().any() else None,'std':float(s.std()) if s.notna().sum()>1 else None,
           'min':float(s.min()) if s.notna().any() else None,'q25':float(s.quantile(.25)) if s.notna().any() else None,
           'median':float(s.median()) if s.notna().any() else None,'q75':float(s.quantile(.75)) if s.notna().any() else None,
           'max':float(s.max()) if s.notna().any() else None}
        if k in BINARIES:d.update({'zeros':int((s==0).sum()),'ones':int((s==1).sum())})
        stats.append(d)
    write_csv(pd.DataFrame(stats),out/'predictor_quality.csv')
    missing=final.groupby('candy_type')[PREDICTORS].agg(lambda s:100*s.isna().mean()).reindex(CLASSES)
    write_csv(missing.reset_index(),out/'missingness_by_class.csv')
    corr=final[NUMERICS].corr(min_periods=30)
    write_csv(corr.reset_index(names='predictor'),out/'numeric_correlations.csv')
    pairs=[{'a':a,'b':b,'r':float(corr.loc[a,b])} for i,a in enumerate(NUMERICS) for b in NUMERICS[i+1:]
           if pd.notna(corr.loc[a,b]) and abs(corr.loc[a,b])>=.9]
    class_rejections=collections.Counter(x[2] for x in rejects)
    summary={'counts':dict(counts),'available_after_cleaning_by_class':available,
       'final_counts':final.candy_type.value_counts().to_dict(),'final_n':len(final),'predictors':PREDICTORS,
       'rejection_reasons':dict(class_rejections),'missing_pct':{k:round(100*final[k].isna().mean(),2) for k in PREDICTORS},
       'complete_case_n':int(final[PREDICTORS].notna().all(axis=1).sum()),
       'observed_predictors_min':int(final[PREDICTORS].notna().sum(axis=1).min()),
       'sampling':'Per-class descending observed-predictor-count tiers, seed-42 random sampling within tiers.',
       'complete_case_by_class':final.assign(cc=final[PREDICTORS].notna().all(axis=1)).groupby('candy_type').cc.sum().astype(int).to_dict(),
       'high_correlations':pairs,'audit_reviewed_n':sum(x['audit_verdict']!='pending' for x in audit_rows),
       'audit_questionable_n':sum(x['audit_verdict'] not in {'pass','pending'} for x in audit_rows),
       'final_sha256':sha256(out/'candy_classification_clean.csv'),
       'source_manifest':manifest,'environment':{k:importlib.metadata.version(k) for k in ['numpy','pandas','pyarrow','requests','reportlab','matplotlib']}}
    summary['python_version']=sys.version.split()[0]
    summary['manual_audit_input_sha256']=sha256(reviews_path) if reviews_path.exists() else None
    dump_json(out/'cleaning_summary.json',summary)
    dictionary(out/'candy_data_dictionary.csv')
    print(json.dumps({k:summary[k] for k in ['counts','available_after_cleaning_by_class','final_counts','missing_pct','final_sha256','audit_reviewed_n']},indent=2),flush=True)
    if 'make_report' in globals():make_report(out,summary,stats,missing,corr,audit_rows)


def validate(df):
    assert len(df)==df.barcode.nunique()
    assert set(df.candy_type)==set(CLASSES)
    assert len(PREDICTORS)>=10
    assert all(df[k].nunique(dropna=True)>=2 for k in PREDICTORS), 'Constant/unusable predictor'
    assert df[NUMERICS].notna().sum(axis=1).ge(5).all()
    for k in NUMERICS:
        s=pd.to_numeric(df[k],errors='raise').dropna()
        assert np.isfinite(s).all() and s.ge(0).all() and s.le(900 if k=='energy_kcal_100g' else 100).all()
    for k in BINARIES:assert set(df[k].dropna().astype(int)).issubset({0,1})
    assert len(df)<=1000 and df.groupby('candy_type').size().le(250).all()


def dictionary(path):
    rows=[]
    def add(name,description,dtype,unit,values,field,method,missing,role):
        rows.append(dict(variable_name=name,description=description,data_type=dtype,measurement_units=unit,
          possible_values=values,original_OFF_source_field=field,transformation_or_extraction_method=method,
          missing_value_handling=missing,role=role))
    add('barcode','Original Open Food Facts product barcode; retain as string to preserve leading zeros.','string','none','8, 12, 13 or 14 decimal digits','code','Copied verbatim; deduplicated including zero-padded GTIN equivalence.','Missing/unsupported identifiers rejected.','identifier; exclude from X')
    add('source_url','Traceable Open Food Facts product page.','string','URL','https://world.openfoodfacts.org/product/{barcode}','code','Construct official product URL.','Never missing.','provenance; exclude from X')
    add('source_snapshot','Pinned official Hugging Face revision.','string','git revision',REVISION,'dataset repository revision','Constant provenance metadata.','Never missing.','provenance; exclude from X')
    add('candy_type','Mutually exclusive verified candy type.','categorical','none','Gummy | Chocolate | Caramel | Chewing Gum','categories_tags; ingredients_text; ingredients_tags; ingredients; product_name; generic_name','Hierarchy expansion, exclusions and corroboration in classify(); not a source-provided ground-truth label.','Uncertain/overlapping assignments rejected.','target y')
    descriptions=['Energy','Total fat','Saturated fat','Total carbohydrates','Total sugars','Dietary fiber','Protein','Salt equivalent']
    for k,desc in zip(NUMERICS,descriptions):
        method='Copy normalized nutrient 100g value; validate range and related nutrient consistency.'
        if k=='energy_kcal_100g':method+=' If absent, convert explicit energy-kj 100g / 4.184.'
        if k=='salt_100g':method+=' If absent, convert sodium 100g * 2.5.'
        add(k,desc+' per 100 grams of solid candy.','float','kcal/100g' if k=='energy_kcal_100g' else 'g/100g','0-900 or blank' if k=='energy_kcal_100g' else '0-100 or blank','nutriments[name='+NUTRIENT_MAP[k]+'][100g]',method,'Blank means missing/invalid; retain reported true zeros; no imputation.','predictor')
    for key in PATTERNS:
        extra={'corn_syrup':' Generic glucose/fructose syrup without a confirmed source remains missing.',
               'palm_oil':' Unspecified vegetable fat may remain missing.',
               'milk':' Includes whey, lactose, casein and dairy butter/cream; excludes named plant butters.',
               'cocoa':' Includes cocoa butter and white chocolate.',
               'peanuts':' Includes peanut butter/oil; precautionary traces do not count.'}.get(key,'')
        add('contains_'+key,'Declared ingredient presence of '+key.replace('_',' ')+'.'+extra,'nullable integer','binary','1=confirmed presence; 0=absent from a sufficiently reliable ingredient list; blank=uncertain',
          'ingredients_text; ingredients_tags; ingredients; ingredients_n; known_ingredients_n; unknown_ingredients_n; states_tags; lang',
          'Multilingual regex + normalized OFF taxonomy IDs; strip trace warnings; see PATTERNS/CANONICAL. Zero requires supported complete-state list, >=3 ingredients, >=30 characters, 100% parser recognition and no unknown ingredients.',
          'Unavailable, truncated, unsupported or insufficiently parsed list cannot supply zero. Positive evidence may still supply 1.','predictor')
    write_csv(pd.DataFrame(rows),path)


def make_report(out,summary,stats,missing,corr,audit_rows):
    """Generate the report from the actual executed results; no model fitting."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from reportlab.lib import colors
    from reportlab.lib.enums import TA_LEFT
    from reportlab.lib.styles import getSampleStyleSheet,ParagraphStyle
    from reportlab.lib.units import inch
    from reportlab.pdfbase import pdfmetrics
    from reportlab.pdfbase.ttfonts import TTFont
    from reportlab.platypus import SimpleDocTemplate,Paragraph,Spacer,Table,TableStyle,PageBreak,Image,KeepTogether
    from reportlab.pdfgen import canvas
    from xml.sax.saxutils import escape
    charts=out/'figures';charts.mkdir(exist_ok=True)
    df=pd.read_csv(out/'candy_classification_clean.csv',dtype={'barcode':str})
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'axes.spines.top':False,'axes.spines.right':False})
    palette=['#227c9d','#584793','#d88a32','#2c927e']
    fig,ax=plt.subplots(figsize=(9,3.8))
    matrix=missing.to_numpy(float)
    im=ax.imshow(matrix,vmin=0,vmax=100,cmap='YlOrBr',aspect='auto')
    ax.set_yticks(range(4),CLASSES)
    ax.set_xticks(range(16),[x.replace('_100g','').replace('contains_','') for x in PREDICTORS],rotation=55,ha='right')
    for i in range(4):
        for j in range(16):ax.text(j,i,f'{matrix[i,j]:.0f}',ha='center',va='center',fontsize=7,color='white' if matrix[i,j]>65 else '#1c2834')
    fig.colorbar(im,ax=ax,label='Missing (%)',shrink=.75)
    fig.tight_layout();fig.savefig(charts/'missingness_by_class.png',dpi=180);plt.close(fig)
    fig,ax=plt.subplots(figsize=(6.4,5.2))
    im=ax.imshow(corr,vmin=-1,vmax=1,cmap='RdBu_r')
    labs=[x.replace('_100g','').replace('energy_kcal','energy').replace('saturated_fat','sat. fat') for x in NUMERICS]
    ax.set_xticks(range(8),labs,rotation=55,ha='right');ax.set_yticks(range(8),labs)
    for i in range(8):
        for j in range(8):ax.text(j,i,f'{corr.iloc[i,j]:.2f}',ha='center',va='center',fontsize=7,color='white' if abs(corr.iloc[i,j])>.65 else 'black')
    fig.colorbar(im,ax=ax,shrink=.8,label='Pearson r (pairwise available)');fig.tight_layout()
    fig.savefig(charts/'numeric_correlations.png',dpi=180);plt.close(fig)
    fig,axs=plt.subplots(4,2,figsize=(9,10))
    for ax,k in zip(axs.flat,NUMERICS):
        data=[df.loc[df.candy_type==c,k].dropna() for c in CLASSES]
        bp=ax.boxplot(data,patch_artist=True,tick_labels=['Gummy','Choc.','Caramel','Gum'],showfliers=True,flierprops={'markersize':2,'alpha':.35})
        for patch,col in zip(bp['boxes'],palette):patch.set_facecolor(col);patch.set_alpha(.65)
        ax.set_title(k,loc='left',fontsize=9,fontweight='bold');ax.set_ylabel('kcal/100g' if 'energy' in k else 'g/100g');ax.tick_params(labelsize=8)
    fig.tight_layout();fig.savefig(charts/'numeric_distributions.png',dpi=170);plt.close(fig)
    fontroot=Path('/usr/share/fonts/truetype/dejavu')
    if fontroot.exists():
        pdfmetrics.registerFont(TTFont('CandySans',str(fontroot/'DejaVuSans.ttf')))
        pdfmetrics.registerFont(TTFont('CandyBold',str(fontroot/'DejaVuSans-Bold.ttf')))
        regular='CandySans';bold='CandyBold'
    else:regular='Helvetica';bold='Helvetica-Bold'
    navy=colors.HexColor('#183442');teal=colors.HexColor('#287f80');light=colors.HexColor('#edf3f3');muted=colors.HexColor('#53636c')
    styles=getSampleStyleSheet()
    styles.add(ParagraphStyle(name='CandyTitle',fontName=bold,fontSize=27,leading=33,textColor=navy,spaceAfter=14))
    styles.add(ParagraphStyle(name='CandyHeading',fontName=bold,fontSize=17,leading=22,textColor=navy,spaceAfter=12))
    styles.add(ParagraphStyle(name='CandySub',fontName=bold,fontSize=11,leading=15,textColor=teal,spaceBefore=9,spaceAfter=5))
    styles.add(ParagraphStyle(name='CandyBody',fontName=regular,fontSize=9,leading=13,textColor=navy,spaceAfter=8))
    styles.add(ParagraphStyle(name='CandySmall',fontName=regular,fontSize=7.1,leading=10,textColor=navy,spaceAfter=3))
    styles.add(ParagraphStyle(name='CandyTiny',fontName=regular,fontSize=6.4,leading=8.7,textColor=navy))
    styles.add(ParagraphStyle(name='CandyHeader',parent=styles['CandySmall'],fontName=bold,textColor=colors.white))
    story=[]
    def p(text,style='CandyBody'):return Paragraph(escape(str(text)).replace('\n','<br/>'),styles[style])
    def para(text,style='CandyBody'):story.append(p(text,style))
    def title(text):para(text,'CandyHeading')
    def sub(text):para(text,'CandySub')
    def table(headers,rows,widths=None,small=False):
        st='CandyTiny' if small else 'CandySmall'
        cells=[[p(x,'CandyHeader') for x in headers]]+[[p('' if x is None else x,st) for x in row] for row in rows]
        t=Table(cells,colWidths=widths,repeatRows=1,hAlign='LEFT')
        t.setStyle(TableStyle([('BACKGROUND',(0,0),(-1,0),navy),('TEXTCOLOR',(0,0),(-1,0),colors.white),
          ('VALIGN',(0,0),(-1,-1),'TOP'),('LEFTPADDING',(0,0),(-1,-1),6),('RIGHTPADDING',(0,0),(-1,-1),6),
          ('TOPPADDING',(0,0),(-1,-1),4),('BOTTOMPADDING',(0,0),(-1,-1),4),
          ('ROWBACKGROUNDS',(0,1),(-1,-1),[colors.white,light]),('LINEBELOW',(0,0),(-1,0),1,teal)]))
        story.append(t);story.append(Spacer(1,10))
    def page():story.append(PageBreak())
    def fmt(v):return '-' if v is None or (isinstance(v,float) and not math.isfinite(v)) else f'{v:.3g}' if isinstance(v,(float,np.floating)) else str(v)
    m=summary['source_manifest'];counts=summary['counts'];N=summary['final_n']
    para('OPEN FOOD FACTS / DATA PREPARATION','CandySub')
    para('Candy classification\nCleaning & quality report','CandyTitle')
    para('Reproducible source snapshot | Random seed 42 | No predictive modeling','CandySub')
    para('Prepared 13 November 2026. This resource documents the code and product records actually used to construct the accompanying CSV. It is a dataset preparation report, not a model evaluation or a claim of manufacturer-verified ground truth.')
    table(['Final observations','Target classes','Candidate predictors','Audited records'],[[N,4,len(PREDICTORS),summary['audit_reviewed_n']]],[125,125,125,125])
    table(['Candy type','Qualifying pool after cleaning','Final sample'],[[c,summary['available_after_cleaning_by_class'].get(c,0),summary['final_counts'].get(c,0)] for c in CLASSES],[170,190,140])
    if N<1000:para('The requested 1,000 observations were not reached. The table above gives the verified available pool; no products were invented or duplicated to fill the shortfall.')
    else:para(f'The requested balanced dataset was achieved: exactly 250 unique products per class. Every selected row has at least five observed nutrition fields; the minimum observed predictor count is {summary["observed_predictors_min"]} of 16. Selection prefers more complete products within every class, with seed-42 sampling inside completeness tiers.')
    sub('Use the feature columns explicitly')
    para('The CSV has four non-predictor columns: barcode, source_url, source_snapshot and candy_type. Use the 16 named predictors listed in the data dictionary as X, and candy_type as y. Keep barcode as text to preserve leading zeros. Blank cells mean missing, not zero.')
    sub('Principal cautions')
    para('Open Food Facts is contributed by volunteers. Source labels, ingredient parsing and nutritional transcription can contain errors. Ingredient-based target corroboration creates a close conceptual relationship between some features and the assigned classes; later model performance must be interpreted in that context. The sample is balanced by design and does not estimate market prevalence.')
    para('Dataset SHA-256: '+summary['final_sha256'],'CandySmall')
    page();title('1 / Source and acquisition')
    para('Source: the official openfoodfacts/product-database repository on Hugging Face, food.parquet. The entire pinned Parquet snapshot was downloaded and its SHA-256 verified. The pipeline screened every row, retaining a broad candy-related source subset before any target assignment.')
    table(['Source property','Recorded value'],[
      ['Repository','https://huggingface.co/datasets/openfoodfacts/product-database'],
      ['Revision',REVISION],['Snapshot size',f'{UPSTREAM_BYTES:,} bytes'],['Upstream records screened',f'{m["upstream_rows_examined"]:,}'],
      ['Access time (UTC)',m['access_date_utc']],['Acquisition','HTTPS streamed download; pyarrow Parquet projection; gzip JSONL archive'],
      ['Upstream SHA-256',UPSTREAM_SHA256],['Category taxonomy',TAXONOMY_URL]], [125,375])
    para('The upstream repository is updated over time, but the revision and content hash above pin the product snapshot. The official category taxonomy was acquired separately and is frozen in the ZIP with its own hash. The packaged source subset preserves selected OFF fields and an added original row index; it contains every record satisfying the broad retrieval screen, including records later rejected. Rare nonfinite upstream floats use lossless JSON marker objects and are restored before numerical validation.')
    sub('Broad retrieval screen')
    para('Retrieve products carrying any of confectioneries, chocolates, chocolate-candies, candies, chewing-gums, gummi-candies or caramels; also retrieve category identifiers containing caramel, karamell, toffee, gumm, chewing-gum or bubble-gum. These broad matches only retrieve candidates. They never by themselves assign candy_type.')
    table(['Screening stage','Records'],[
      ['All food records examined',f'{m["upstream_rows_examined"]:,}'],['Outside broad retrieval screen',f'{m["upstream_rows_examined"]-m["broad_candidates_retrieved"]:,}'],
      ['Candy-related candidates retained for detailed cleaning',f'{m["broad_candidates_retrieved"]:,}']], [375,125])
    sub('Initial exact root category counts (overlap possible)')
    table(['Original OFF category identifier','Candidates carrying identifier'],[[k,v] for k,v in m['initial_exact_root_tag_counts'].items()],[330,170])
    para('Official source links: https://world.openfoodfacts.org/data ; https://openfoodfacts.github.io/documentation/docs/Product-Opener/api/ . Database attribution: Open Food Facts contributors. Database licensed under ODbL; individual database contents under the Database Contents License. Product images are not redistributed.','CandySmall')
    page();title('2 / Target definitions and deterministic rules')
    para('Expand every category identifier through all ancestors in the archived official taxonomy. Reject overlapping target branches before choosing a class; there is no class-priority tie breaker. Product names support verification but are never the only evidence.')
    table(['Class','Required category and ingredient evidence'],[
      ['Gummy','gummi-candies hierarchy, plus confirmed gelatin or pectin. Exclude marshmallows, licorice, fruit leather, supplements and chocolate/caramel combinations. Starch-only gummies are outside this conservative operational definition.'],
      ['Chocolate','chocolates hierarchy and confirmed cocoa/cocoa butter. Require solid-chocolate classification; reject filled chocolate, caramel, gelatin, wafers/biscuits and uncertain chocolate-coated confectionery. White chocolate can qualify through cocoa butter.'],
      ['Caramel','caramels hierarchy plus a corroborated candy form, or a specific soft-caramel subtype. Generic descriptions can corroborate marketing names. Broad candies/confectioneries require an explicit caramel/toffee identity. All require declared sugar/syrup plus dairy, with no cocoa, gelatin, gum base, fruit/nut mixture or excluded format.'],
      ['Chewing Gum','chewing-gums hierarchy plus a declared gum base (multilingual text or recognized ingredient ID). Reject lollipop combinations and competing candy identities.']],[85,415])
    sub('Conservative exclusions')
    para('Reject liquid caramel, sauces, spreads, desserts, biscuits, cakes, beverages, popcorn, supplements and obsolete products. Reject assortment identifiers or assortment names, incompatible target branches, insufficient identity evidence, and products with an explicit competing caramel identity. Caramel products also reject fudge and strongly fruit/mint/coffee-flavoured generic candies; this narrows the scope toward plain caramel confectionery.')
    table(['Class','Confidently classified before nutrition/completeness','Pool after all cleaning'],[[c,counts.get('classified_'+c,0),summary['available_after_cleaning_by_class'].get(c,0)] for c in CLASSES],[100,225,175])
    para('The full snapshot screen includes the broader confectionery/candy branches and caramel/toffee category variants, rather than relying only on one narrow caramel API query. Every category assignment and exclusion is implemented in classify(); no source class labels were silently changed.')
    para('Language traps are handled explicitly: Italian caramelle and Spanish caramelos can mean candy generally, so they do not alone supply the caramel/toffee name signal. Lactic acid words such as Milchsaure do not confirm milk. Unfilled chocolate checks examine nonstandard category text, pastry ingredients and dominant nuts as well as standardized identifiers. The conservative caramel corroboration requirement omits vegan caramels and is a documented coverage limitation.','CandySmall')
    para('Gummy scope also excludes regular Hi-Chew, Starburst and Maoam fruit-chew product identities unless the source explicitly identifies a gummy/gelified version. A broad gummi tag plus gelatin used as a binder is insufficient for those named fruit-chew families. This conservative identity rule does not reinterpret their ingredient measurements.','CandySmall')
    page();title('3 / Cleaning flow and rejection accounting')
    classified=sum(counts.get('classified_'+c,0) for c in CLASSES)
    pool=sum(summary['available_after_cleaning_by_class'].values())
    table(['Major cleaning step','Rejected / not selected','Retained'],[
      ['Broad source screen',m['upstream_rows_examined']-counts['broad_candidates'],counts['broad_candidates']],
      ['Classification and essential identity evidence',counts.get('classification_rejected',0),classified],
      ['Manual audit exclusions',counts.get('manual_exclusions',0),classified-counts.get('manual_exclusions',0)],
      ['Liquid quantity basis',counts.get('liquid_unit_rejected',0),classified-counts.get('manual_exclusions',0)-counts.get('liquid_unit_rejected',0)],
      ['Observed-value requirement',counts.get('insufficient_predictors',0),len(pd.read_csv(out/'duplicate_resolution.csv'))+pool],
      ['Barcode and product duplication',counts.get('duplicates_removed',0),pool],
      ['Seeded selection, up to 250/class',pool-N,N]], [280,110,110])
    para('Classification reasons are mutually exclusive first-failure reasons. Nutrition repairs are field-level actions and can co-occur on one product; they are not additional product rejections. Eligible products not selected are valid records outside the final random sample.')
    sub('First-failure rejection reasons')
    table(['Reason','Records'],[[k,v] for k,v in sorted(summary['rejection_reasons'].items(),key=lambda x:-x[1])],[420,80],small=True)
    page();title('4 / Missingness and usable predictors')
    para(f'All 16 requested predictors were retained without substitutions. No class-level, global-average or zero imputation was used. Every selected product has at least five of eight nutrition measurements. The minimum observed predictor count is {summary["observed_predictors_min"]} of 16. Within each class, fill the 250 places from the highest observed-predictor-count tier downward, using pandas random_state=42 to sample within each tier. This quality preference affects representativeness; it does not use model performance.')
    table(['Predictor','Observed %','Missing %','Unique','0 / 1 (binary only)'],[[s['predictor'],f'{s["nonmissing_pct"]:.1f}',f'{s["missing_pct"]:.1f}',s['unique_nonmissing'],f'{s.get("zeros","")} / {s.get("ones","")}' if s['predictor'] in BINARIES else '-'] for s in stats],[210,70,70,55,95],small=True)
    sub('Complete-case filtering trade-off')
    para(f'Only {summary["complete_case_n"]} of {N} rows are complete across all 16 predictors. Counts by class: '+', '.join(f'{c}: {summary["complete_case_by_class"].get(c,0)}' for c in CLASSES)+'. Dropping every incomplete row would discard many genuine products and disproportionately remove classes with ambiguous syrup origins or less reliably parsed ingredient text. Missing values therefore remain explicit.')
    flags=[]
    for s in stats:
        k=s['predictor'];rng=float(missing[k].max()-missing[k].min())
        if s['unique_nonmissing']<5 and k in NUMERICS:flags.append(k+': few unique numeric values')
        if k in BINARIES and min(s.get('ones',0),s.get('zeros',0))<.05*max(1,s['nonmissing_n']):flags.append(k+': minority value <5% of observed rows')
        if rng>=20:flags.append(k+f': class availability gap {rng:.1f} percentage points')
    para('Quality flags: '+'; '.join(flags) if flags else 'No low-variation or large class-availability flags under the stated thresholds.','CandySmall')
    page();title('5 / Availability by class')
    para('Cells show missing percentages. Confirmed zero is observed data. Blank ingredient values express uncertainty, including unsupported or incompletely parsed lists and unspecified ingredient origins.')
    story.append(Image(str(charts/'missingness_by_class.png'),width=500,height=211))
    sub('Selection and missingness bias')
    para('The dataset represents qualifying, documented products in Open Food Facts, rather than a random sample of all candies sold worldwide. Barcode coverage, geographic contribution patterns, supported ingredient languages and the nutrition completeness filter can change brand and country representation. Fixed class balance further changes prevalence.')
    para('The absence rule is intentionally strict. Lists need a supported language, at least three ingredients, at least 30 characters, an ingredients-completed state, balanced brackets, 100% parser recognition and no unknown ingredients. Clear truncations and unknown-list markers cannot supply zero. These checks are quality proxies; they cannot prove that a contributor transcribed every manufacturer ingredient. Missingness may itself carry source-language or documentation information.')
    table(['Ingredient language among selected records','Products'],[[k,v] for k,v in collections.Counter(x['ingredient_language'] for x in [json.loads(z) for z in (out/'selected_source_metadata.jsonl').read_text().splitlines()]).most_common()],[360,140])
    page();title('6 / Nutrition validation and distributions')
    para('Use unprepared OFF nutriments[*][100g], already normalized by OFF; do not rescale source display units such as mg. Use solid candy categories and reject explicit liquid units. Serving-based labels qualify only through OFF-provided normalized 100g values. Ignore prepared-product nutrition.')
    table(['Numeric predictor','n','Mean','SD','Min','Q1','Median','Q3','Max'],[[s['predictor'].replace('_100g',''),s['nonmissing_n']]+[fmt(s[x]) for x in ['mean','std','min','q25','median','q75','max']] for s in stats if s['predictor'] in NUMERICS],[135,35,47,47,47,47,48,47,47],small=True)
    sub('Validation rules actually executed')
    para('Nonfinite, negative and >100 g/100 g mass values become missing; energy outside 0-900 kcal/100 g becomes missing. Sugars > carbohydrates +1 g invalidate sugars; saturates > fat +0.5 g invalidate saturates. A fat + carbohydrate + protein sum >105 g invalidates those affected fields. kJ/kcal disagreement beyond max(10 kcal, 5%) invalidates energy; salt/sodium disagreement beyond max(0.05 g, 10%) invalidates salt. True reported zeros remain zeros.')
    para('Convert absent kcal from explicit kJ/4.184, and absent salt from explicit sodium*2.5; these are measurement-equivalence conversions, never imputation. Energy below 7*fat +3*protein +3*sugars (20 kcal tolerance) becomes missing. This loose bound allows rounding; no exact Atwater equation is imposed on polyol-rich gum. Fiber is omitted from the macro sum because carbohydrate conventions differ. Export nutrition uses six significant digits; original float precision remains archived.')
    actions=pd.read_csv(out/'nutrition_cleaning_actions.csv')
    action_counts=actions.action.value_counts()
    action_rows=[[k,v] for k,v in action_counts.items() if 'impossible -> missing' not in k]
    invalid=[(k.replace(' impossible -> missing',''),int(v)) for k,v in action_counts.items() if 'impossible -> missing' in k]
    if invalid:
        action_rows.append(['Impossible/nonfinite/out-of-range values -> missing: '+', '.join(f'{k}={v}' for k,v in invalid),sum(v for k,v in invalid)])
    table(['Field-level action among classified candidates','Occurrences'],action_rows,[420,80],small=True)
    page();title('7 / Numeric distributions by candy type')
    para('Boxplots summarize observed values only. Dots are distributional outliers, not automatically errors; valid extremes are retained after range and consistency checks. Axis units differ between energy and nutrient masses. No model was fit.')
    story.append(Image(str(charts/'numeric_distributions.png'),width=490,height=544))
    page();title('8 / Correlation checks')
    para('Pearson correlations use pairwise available values and at least 30 joint observations. They describe the prepared dataset, including deliberate class balance, and are not estimates of causal relationships. No variables were removed based on correlation or predictive performance.')
    story.append(Image(str(charts/'numeric_correlations.png'),width=435,height=353))
    sub('Very high absolute correlations (|r| >= 0.90)')
    table(['Predictor A','Predictor B','r'],[[x['a'],x['b'],f'{x["r"]:.3f}'] for x in summary['high_correlations']] or [['None','-', '-']],[215,215,70])
    para('The machine-readable quality tables include the full correlation matrix, every predictor distribution and availability by class. Correlation is assessed only for the eight measured nutrition predictors; ingredient presence depends partly on the confidence rules for class assignment.')
    page();title('9 / Ingredient extraction methodology')
    para('Select English ingredient text when present; otherwise prefer the source main-language list and supported translations. Normalize Unicode accents/case and HTML/allergen markup. Remove precautionary trace statements before text matching. Use multilingual ingredient synonyms plus OFF normalized ingredient IDs; unsupported or insufficiently parsed lists cannot provide a zero.')
    table(['Indicator','Confirmed presence includes / limitations'],[
      ['contains_cocoa','Cocoa/cacao/kakao, chocolate forms, cocoa mass and cocoa butter. White chocolate is included.'],
      ['contains_milk','Milk/lait/latte/leche/leite/melk/milch; whey, lactose, casein; dairy butter/cream. Explicit plant butters/creams are removed from generic dairy-word matching.'],
      ['contains_gelatin','Gelatin/gelatine/gelatina and supported localized forms. Gelatin source species does not change the indicator.'],
      ['contains_pectin','Pectin/pectine/pektin/pectina, E440 variants.'],
      ['contains_citric_acid','Citric acid/acide citrique/acido citrico/Citronensaure/citroenzuur, E330.'],
      ['contains_corn_syrup','Only explicit corn/maize syrup or the corresponding canonical ID. Generic glucose/fructose syrup has unknown grain origin and can remain missing.'],
      ['contains_palm_oil','Palm oil/fat/kernel/olein, huile de palme, olio di palma, aceite de palma and equivalent IDs. Some unspecified vegetable-fat descriptions remain uncertain.'],
      ['contains_peanuts','Peanut/groundnut/arachide/cacahuete/mani/amendoim/Erdnuss/pinda; peanut butter/oil. Tree nuts and precautionary traces do not count.']],[125,375])
    sub('Meaning of 0, 1 and blank')
    para('1: a target ingredient appears in the actual ingredient body, or a canonical target ID is corroborated by an otherwise reliable list. 0: no target match in a sufficiently reliable list and no unresolved origin ambiguity. Blank: insufficient confidence about presence/absence. These are declared-ingredient indicators, not allergen-safety determinations. Source allergen and trace tags are preserved for audit but are not used to turn trace exposure into presence. Plant milks/butters, lactic-acid words (e.g. Milchsaure) and artificial butter flavour do not by themselves confirm dairy.')
    para('Supported zero-assignment languages are English, French, German, Spanish, Italian, Portuguese, Dutch and Polish. Canonical OFF IDs improve coverage across languages, but the pipeline does not claim exhaustive translation. Exact executable regular expressions and canonical matching rules are in PATTERNS, CANONICAL and ingredient_features() in the supplied script.')
    page();title('10 / Duplicate resolution and limitations')
    dup=pd.read_csv(out/'duplicate_resolution.csv')
    para(f'{len(dup):,} duplicate or probable repeated-product rows were removed after classification and completeness checks. Prefer the record with more observed predictor values, then the more recent modification time, then the smaller barcode as a deterministic tie breaker.')
    table(['Duplicate rule','Removed'],[[k,v] for k,v in dup.reason.value_counts().items()],[420,80])
    para('Remove identical barcodes and barcodes equivalent after stripping leading zero padding (UPC/EAN equivalence). For different barcodes, flag the same normalized brand plus normalized product name, after removing package-size text, when normalized ingredient bodies or rounded eight-nutrient signatures also match. Different package sizes of an otherwise identical product can therefore collapse to one representative.')
    para('This conservative rule does not prove every remaining barcode is a distinct recipe. Translated names, regional formulations, brand aliases, changed recipes and differently named package variants may leave residual duplication. Conversely, generic names and rounded nutrition can occasionally merge distinct products. The complete duplicate log identifies removals for review; original source records remain in the archive.')
    sub('Other material limitations')
    para('Crowdsourced categories are imperfect. Nutrition field checks detect implausibility and internal inconsistency but do not verify labels against laboratory assays. Strong category and ingredient requirements deliberately omit uncertain products, starch-only gummies, many filled/coated chocolates and ambiguous caramel-flavoured candies. These choices improve separation while reducing representativeness.')
    para('Some features are also evidence used to corroborate candy identity. That relationship can make later prediction easier and limits conclusions about discovering independent determinants of candy type. The target is an operational, rule-verified category, not independently manufacturer-annotated ground truth. No class label was encoded directly into any predictor, and missing values were never filled using candy_type.')
    sub('Audit scope')
    para('The next pages record the seed-42 sample of 10 selected products per class. Each review compares original/expanded category identifiers, product identity and the ingredient body. This is a manual record-evidence audit of source metadata; it is not a physical product inspection or an image-label audit. The JSON/CSV audit files preserve the full evidence and notes.')
    para('Earlier audit iterations exposed Dubai-style filled chocolate, cookie/pastry combinations, nut-dominant clusters, apple/fruit caramels, mislabeled savory ingredients and generic-language candy words. General exclusion/matching rules were corrected and the complete pipeline and random audit were rerun. These corrections are executable in the script; no final CSV row was edited by hand.','CandySmall')
    for cls in CLASSES:
        page();title('11 / Manual audit - '+cls)
        group=[x for x in audit_rows if x['candy_type']==cls]
        para(f'10 products sampled from the final {cls} rows with pandas random_state=42. Barcode order below is for readability. Verdicts record an independent review of the retrieved record evidence.')
        table(['Barcode / product','Review finding'],[[x['barcode']+'\n'+x['product_name'][:130],x['audit_verdict'].upper()+': '+x['audit_note']] for x in group],[200,300],small=True)
        para('Audit evidence is supplied in manual_audit.csv and manual_audit_sample.json, including product URLs, original tags, expanded tags, full selected ingredient text, source revision and source row. Questionable rows must be excluded through source/manual_audit_reviews.json and the pipeline rerun; the final CSV is never patched manually.','CandySmall')
    page();title('12 / Reproduction and validation')
    sub('Reproduce the packaged snapshot')
    para('1. Extract candy_dataset_complete.zip and change into its directory.\n2. Use Python 3.11+ (the executed environment is recorded below). Create a virtual environment if desired.\n3. Install: python -m pip install -r requirements.txt\n4. Run: python candy_data_cleaning.py --source-dir source --output-dir output\n5. The script verifies archived source hashes, applies every rule, samples with random_state=42 and regenerates the CSV, dictionary, audit files, quality tables, figures and this report.')
    sub('Rebuild from the upstream source')
    para('The ZIP includes all broad candidate records needed for exact offline reproduction, the archived category taxonomy and audit decisions. The full 8 GB Parquet is not duplicated in the ZIP. With no candidate archive, the script downloads the fixed revision, checks its full SHA-256 and screens all rows. Preserve the archived taxonomy and audit decisions when rebuilding: the live taxonomy URL can change. A newly downloaded taxonomy must not silently replace the archived taxonomy in a same-snapshot reproduction.')
    table(['Package','Executed version'],[['Python',summary['python_version']]]+[[k,v] for k,v in summary['environment'].items()],[300,200])
    sub('Validation assertions')
    para('Assert unique original barcodes; exactly the four permitted target labels; at least 10 predictor columns with genuine variation; at least five observed nutrition measurements per product; numeric finite/range checks; binary values restricted to 0/1/missing; at most 250 rows per class and 1,000 in total. All records originate in the source archive. A separate rerun comparison verifies identical output hashes for reproducibility; its result is in reproducibility_check.json.')
    para('The cleaning pipeline uses no machine-learning library, trains no classifier and performs no performance-driven feature selection. The manual review file is an explicit source input; its final contents are included and hashed in the package manifest.')
    sub('Original source fields')
    para(', '.join(FIELDS),'CandySmall')
    def footer(c,doc):
        c.setFillColor(navy);c.rect(0,770,612,22,fill=1,stroke=0)
        c.setFont(regular,7);c.setFillColor(colors.white);c.drawString(54,777,'CANDY DATASET / CLEANING & QUALITY')
        c.setFillColor(muted);c.drawString(54,30,'Open Food Facts contributors | pinned snapshot | no predictive modeling')
        c.drawRightString(558,30,str(doc.page))
    class StableCanvas(canvas.Canvas):
        def __init__(self,*a,**kw):kw['invariant']=1;super().__init__(*a,**kw)
    doc=SimpleDocTemplate(str(out/'candy_cleaning_report.pdf'),pagesize=(612,792),rightMargin=56,leftMargin=56,topMargin=54,bottomMargin=48,
       title='Candy classification dataset - cleaning and quality report',author='Data preparation project; source: Open Food Facts contributors')
    doc.build(story,onFirstPage=footer,onLaterPages=footer,canvasmaker=StableCanvas)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source-dir',type=Path,default=Path('source'))
    p.add_argument('--output-dir',type=Path,default=Path('output'))
    p.add_argument('--acquire-only',action='store_true')
    args=p.parse_args()
    m=acquire(args.source_dir)
    print(json.dumps(m,indent=2),flush=True)
    if not args.acquire_only:
        build(args.source_dir,args.output_dir,m)


if __name__=='__main__':main()
