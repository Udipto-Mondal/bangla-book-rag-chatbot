import json

with open('data/chander_pahar_full.json', encoding='utf-8') as f:
    chaps = json.load(f)

terms = ['আল্‌ভারেজ', 'আলভারেজ', 'জিম্ কার্টার', 'রিখ্‌টারস্‌ভেল্ড', 'বুনিপ', 'ওল্‌-গোইগোই', 'আগ্নেয়গিরি', 'কালাহারি', 'ইটালীয়', 'সিংহ', 'মুমূর্ষু']

for c in chaps:
    num = c.get('chapter_num')
    name = c.get('chapter_name')
    t = c.get('text', '')
    found = [term for term in terms if term in t]
    if found:
        print(f"Chap {num} ({name}): {found}")
