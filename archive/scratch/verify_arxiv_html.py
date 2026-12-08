import csv, json, urllib.request, re, html

papers = {x['id']: x['identifier'] for x in csv.DictReader(open('research/LITERATURE_REVIEW.csv', encoding='utf-8'))}
d = json.load(open('scratch/verified_metadata.json', encoding='utf-8'))

for k, v in list(d.items()):
    if v.get('source') == 'arxiv_missing':
        ref = papers.get(k, '')
        m = re.search(r'(\d{4}\.\d{4,5})', ref)
        aid = m.group(1) if m else ('2612.05173' if k == 'Kalif2026' else None)
        if not aid:
            continue
        try:
            page = urllib.request.urlopen(urllib.request.Request(f'https://arxiv.org/abs/{aid}', headers={'User-Agent': 'Mozilla/5.0'}), timeout=10).read().decode('utf-8', errors='ignore')
            titles = re.findall(r'<meta name="citation_title" content="(.*?)"', page)
            authors = re.findall(r'<meta name="citation_author" content="(.*?)"', page)
            dates = re.findall(r'<meta name="citation_date" content="(.*?)"', page)
            title = html.unescape(titles[0]) if titles else None
            authors = [html.unescape(a) for a in authors]
            year = int(dates[0][:4]) if dates else None
            d[k] = {'source': 'arxiv_html', 'arxiv_id': aid, 'title': title, 'authors': authors, 'year': year}
            print('ARXIV OK', k, aid, year, (title or '')[:55])
        except Exception as e:
            print('ARXIV ERR', k, aid, e)

json.dump(d, open('scratch/verified_metadata.json', 'w', encoding='utf-8'), indent=2, ensure_ascii=False)
