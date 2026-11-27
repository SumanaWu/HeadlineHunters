"""Create native editable Word paragraphs/tables from captured report content."""
import json
from pathlib import Path
from html.parser import HTMLParser
from docx import Document
from docx.shared import Inches,Pt,RGBColor
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT,WD_CELL_VERTICAL_ALIGNMENT

ROOT=Path(__file__).resolve().parents[1]
class RichText(HTMLParser):
    def __init__(self,paragraph):super().__init__();self.p=paragraph;self.bold=0;self.italic=0
    def handle_starttag(self,tag,attrs):
        if tag=='b':self.bold+=1
        if tag=='i':self.italic+=1
        if tag=='br':self.p.add_run().add_break()
    def handle_endtag(self,tag):
        if tag=='b':self.bold=max(0,self.bold-1)
        if tag=='i':self.italic=max(0,self.italic-1)
    def handle_data(self,data):
        r=self.p.add_run(data);r.bold=True if self.bold else None;r.italic=True if self.italic else None

def render(items, path):
    doc=Document();section=doc.sections[0]
    section.page_width=Inches(8.5);section.page_height=Inches(11)
    section.left_margin=section.right_margin=Inches(.62)
    section.top_margin=Inches(.5);section.bottom_margin=Inches(.55)
    section.footer_distance=Inches(.24)
    for name,size,leading,space in [('Normal',10.3,13.1,7),('Caption',8.2,10.2,7),('Title',20,23,9),('Heading 1',14,17,10),('Heading 2',11.5,14,7)]:
        st=doc.styles[name];st.font.name='Arial';st.font.size=Pt(size);st.font.color.rgb=RGBColor(0,0,0)
        st.font.bold=name.startswith('Heading');st.font.italic=False
        st.paragraph_format.line_spacing=Pt(leading);st.paragraph_format.space_after=Pt(space);st.paragraph_format.space_before=Pt(0)
        st.paragraph_format.keep_with_next=name in ('Title','Heading 1','Heading 2')
        for node in list(st.element.xpath('.//w:pBdr')):node.getparent().remove(node)
    for item in items:
        kind=item['type']
        if kind=='break':doc.add_page_break()
        elif kind=='paragraph':
            style={'BodyReport':'Normal','CaptionReport':'Caption','Heading1':'Heading 1','Heading2':'Heading 2','Title':'Title'}[item['style']]
            p=doc.add_paragraph(style=style);RichText(p).feed(item['text'])
        elif kind=='image':
            p=doc.add_paragraph();p.paragraph_format.line_spacing=1.0;p.paragraph_format.space_after=Pt(3);p.paragraph_format.keep_with_next=True
            p.add_run().add_picture(item['file'],width=Inches(item['width']),height=Inches(item['height']))
        elif kind=='table':
            table=doc.add_table(rows=0,cols=len(item['widths']));table.alignment=WD_TABLE_ALIGNMENT.LEFT;table.autofit=False
            for column,width in zip(table.columns,item['widths']):column.width=Inches(width)
            borders=OxmlElement('w:tblBorders')
            for edge in ('top','left','bottom','right','insideH','insideV'):
                el=OxmlElement('w:'+edge);el.set(qn('w:val'),'single');el.set(qn('w:sz'),'4');el.set(qn('w:color'),'D9D9D9');borders.append(el)
            table._tbl.tblPr.append(borders)
            for i,values in enumerate(item['rows']):
                row=table.add_row()
                if i==0:
                    repeat=OxmlElement('w:tblHeader');row._tr.get_or_add_trPr().append(repeat)
                no_split=OxmlElement('w:cantSplit');row._tr.get_or_add_trPr().append(no_split)
                for j,text in enumerate(values):
                    cell=row.cells[j];cell.width=Inches(item['widths'][j]);cell.vertical_alignment=WD_CELL_VERTICAL_ALIGNMENT.CENTER
                    p=cell.paragraphs[0];p.style=doc.styles['Caption'];p.paragraph_format.space_after=Pt(3);p.paragraph_format.space_before=Pt(3)
                    RichText(p).feed(text)
                    if i==0:
                        shade=OxmlElement('w:shd');shade.set(qn('w:fill'),'E3EEF3');cell._tc.get_or_add_tcPr().append(shade)
                        for r in p.runs:r.bold=True
            doc.add_paragraph().paragraph_format.space_after=Pt(0)
    footer=section.footer.paragraphs[0];footer.style=doc.styles['Caption'];footer.paragraph_format.space_after=Pt(0)
    footer.add_run('HeadlineHunters | CIS 5190 | Group 151595')
    footer.paragraph_format.tab_stops.add_tab_stop(Inches(6.9));footer.add_run('\t')
    field=OxmlElement('w:fldSimple');field.set(qn('w:instr'),'PAGE');footer._p.append(field)
    doc.core_properties.title='HeadlineHunters News Source Classification'
    doc.core_properties.author='Geyang Wu; Yongyan Zhou; Jiayi Pan'
    doc.save(path)
    print(path)

def main():
    items=json.loads((ROOT/'tmp/report_content.json').read_text(encoding='utf-8'))
    render(items, ROOT/'output/report/Project_B_Report_DRAFT.docx')

if __name__=='__main__':main()
