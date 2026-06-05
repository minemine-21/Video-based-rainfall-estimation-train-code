from pathlib import Path
from PIL import Image
import openpyxl
base = Path(r"D:\0-Grade0\1-Rainfall Monitoring based on CV\train\Train_data\1-铁塔数据\2-云南\数据-0602\度假区水务-滇池大酒店水体景观堰\雨量计")
files = sorted(base.glob('*.png'), key=lambda p: int(p.stem))
print('png_count', len(files))
for p in files[:3]:
    with Image.open(p) as img:
        print(p.name, img.size, img.mode)
wb = openpyxl.load_workbook(base / '1010_0602.xlsx')
print('sheets', wb.sheetnames)
ws = wb[wb.sheetnames[0]]
print('sheet_title', ws.title, 'rows', ws.max_row, 'cols', ws.max_column)
for row in ws.iter_rows(min_row=1, max_row=min(8, ws.max_row), values_only=True):
    print(row)
