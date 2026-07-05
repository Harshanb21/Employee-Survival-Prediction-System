import requests
import re

try:
    res = requests.post('http://localhost:5000/api/train')
    with open('error3.html', 'w', encoding='utf-8') as f:
        f.write(res.text)
    
    print('Extracting traceback...')
    text = res.text
    if 'class="traceback"' in text:
        start = text.find('<div class="traceback">')
        tb = text[start:start+4000]
        clean = re.sub(r'<[^>]+>', ' ', tb)
        print(clean.strip())
    else:
        print('No traceback found. Full text snippet:')
        print(text[:500])
except Exception as e:
    print('Exception:', e)
