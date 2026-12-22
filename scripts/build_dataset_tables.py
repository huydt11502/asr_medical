"""Render dataset statistics already computed by dataset_overview*.py."""
import argparse
import json
from pathlib import Path


def integer(v): return f'{v:,}'.replace(',', '.')
def number(v): return f'{v:,.2f}'.replace(',', 'X').replace('.', ',').replace('X', '.')
def pct(n, total): return number(100 * n / total) + '%'
def table(headers, rows):
    lines = ['| ' + ' | '.join(headers) + ' |', '| ' + ' | '.join(['---'] * len(headers)) + ' |']
    return '\n'.join(lines + ['| ' + ' | '.join(map(str, row)) + ' |' for row in rows])


def main():
    p=argparse.ArgumentParser()
    p.add_argument('input',type=Path)
    p.add_argument('output',type=Path)
    a=p.parse_args()
    data=json.loads(a.input.read_text(encoding='utf8'))
    overlap_file=a.input.parent / 'speaker_overlap_vimd.json'
    overlap=json.loads(overlap_file.read_text(encoding='utf8')) if overlap_file.exists() else None
    result=['# Thống kê tổng quan VietMed-L và ViMD',
      'Thống kê trên hai phiên bản dữ liệu đã tải. VietMed dùng train/dev/test; ViMD dùng train/valid/test. Tổng thời lượng VietMed tính từ cột `duration`, ViMD tính từ số mẫu và tần số lấy mẫu của audio. Lấy hai chữ số thập phân nên tổng các ô có thể chênh số làm tròn.',
      f'Nguồn dữ liệu: [VietMed](https://huggingface.co/datasets/leduckhai/VietMed), [ViMD](https://huggingface.co/datasets/nguyendv02/ViMD_Dataset). Mã và dữ liệu tổng hợp: `scripts/dataset_overview_quick.py`, `scripts/dataset_overview.py`, `{a.input.as_posix()}`.']
    for name in ('vietmed','vimd'):
        d=data[name]; split=['train','dev' if name=='vietmed' else 'valid','test','total']
        result.append('## '+('VietMed-L' if name=='vietmed' else 'ViMD'))
        rows=[]
        for label,key in [('Số câu','rows'),('Số giờ','hours'),('Mã người nói duy nhất','speaker_ids'),('Token cách khoảng trắng (v0.1)','tokens_whitespace_v01'),('Token duy nhất (v0.1)','unique_tokens_v01')]:
            vals=[d[s][key] for s in split]
            rows.append([label]+[number(v) if key=='hours' else integer(v) for v in vals])
        result.append(table(['Chỉ tiêu','Train','Dev / valid','Test','Tổng'],rows))
        bins=d['total']['duration_seconds']['bins']; total=d['total']['rows']
        result.append('**Độ dài đoạn âm thanh**, toàn bộ các tập:')
        result.append(table(['Khoảng thời lượng','Số câu','Tỷ lệ'],[[k,integer(bins[k]),pct(bins[k],total)] for k in ['<5','5-<10','10-<20','>=20']]))
        reg=d['total']['regions']
        regrows=[]
        for k,v in sorted(reg.items(),key=lambda x:-x[1]['rows']):
            counts=[d[s]['regions'].get(k,{}).get('rows',0) for s in split[:3]]
            regrows.append([k,*map(integer,counts),integer(v['rows']),pct(v['rows'],total),number(v['hours']) if v['hours'] is not None else 'Chưa tính'])
        result.append('**Nhãn giọng / vùng** theo dữ liệu gốc:')
        result.append(table(['Nhãn gốc','Train','Dev / valid','Test','Tổng câu','Tỷ lệ câu','Tổng giờ'],regrows))
        if d['total']['conditions']:
            result.append('**Điều kiện ghi âm** theo dữ liệu gốc:')
            result.append(table(['Nhãn gốc','Train','Dev','Test','Tổng câu','Tỷ lệ câu','Tổng giờ'],[[k,*[integer(d[s]['conditions'].get(k,{}).get('rows',0)) for s in split[:3]],integer(v['rows']),pct(v['rows'],total),number(v['hours'])] for k,v in sorted(d['total']['conditions'].items(),key=lambda x:-x[1]['rows'])]))
        else:
            result.append('**Điều kiện ghi âm:** bản ViMD này không có cột điều kiện ghi âm tương ứng VietMed; nguồn được mô tả là bản tin của đài tỉnh/thành. Không tự suy ra số liệu về nhiễu hay thiết bị.')
        gender=d['total']['gender_labels']
        result.append('**Nhãn giới tính** là số câu, không phải số người nói:')
        result.append(table(['Nhãn gốc','Train','Dev / valid','Test','Tổng câu'],[[k,*[integer(d[s]['gender_labels'].get(k,0)) for s in split[:3]],integer(v)] for k,v in sorted(gender.items())]))
    result.extend(['## Cách hiểu và giới hạn',
      '- **Số người nói:** đếm giá trị `speaker_name` (VietMed) hoặc `speakerID` (ViMD). Cột tổng là số mã duy nhất trên ba tập, không cộng máy móc các số của từng tập. Cần kiểm tra ý nghĩa và chất lượng mã trước khi kết luận số người thật.',
      '- **Token** là phần tử tách bằng khoảng trắng sau chuẩn hóa v0.1; trong tiếng Việt thường gần với âm tiết, không nhất thiết là “từ” đã tách bằng bộ tách từ. Do quy tắc và phiên bản có thể khác, không đồng nhất số token duy nhất của báo cáo này với số “unique-word” trong bài ViMD.',
      '- Nhãn giới tính ViMD được dataset card mô tả: `0` là nữ, `1` là nam. Đây là nhãn được cung cấp, bảng đếm số câu chứ không đếm số người.',
      '- **Tỷ lệ vùng/điều kiện** tính trên số câu, không phải tỷ lệ số người nói hoặc thời lượng. Nhãn vùng ViMD là nhãn sẵn có của bộ dữ liệu; nhãn VietMed gồm 6 nhóm và chưa tự gom về 3 miền.',
      (f"- **Mã speakerID ViMD trùng giữa các tập:** train–valid {overlap['train_valid']}, train–test {overlap['train_test']}, valid–test {overlap['valid_test']}. Đây là đối chiếu mã, cần kiểm tra nguyên nhân và xác nhận có phải cùng người thật trước khi kết luận rò rỉ." if overlap else '- Chưa có file kiểm tra mã người nói trùng giữa các tập ViMD.'),
      ('- Giờ theo vùng ViMD được cộng trực tiếp từ thời lượng từng đoạn âm thanh.' if all(v['hours'] is not None for v in data['vimd']['total']['regions'].values()) else '- Giờ theo vùng ViMD chưa có trong lần tính nhanh; không suy ra bằng cách lấy tỷ lệ số câu nhân tổng số giờ.'),
      '- Chưa coi 12 ứng viên tại `data/terms/medical_terms_draft.csv` là danh sách đầy đủ các thuật ngữ y khoa.'])
    a.output.parent.mkdir(parents=True,exist_ok=True)
    a.output.write_text('\n\n'.join(result)+'\n',encoding='utf8')


if __name__=='__main__': main()
