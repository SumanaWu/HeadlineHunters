"""Render the same report content as the editable Word build without Office automation."""
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import inch
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import Image, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle


def render_pdf(items,path):
    fonts = Path('C:/Windows/Fonts')
    for name,file in (('ReportArial','arial.ttf'),('ReportArialBold','arialbd.ttf')):
        pdfmetrics.registerFont(TTFont(name,str(fonts/file)))
    pdfmetrics.registerFontFamily('ReportArial',normal='ReportArial',bold='ReportArialBold')
    styles = {}
    for name,size,leading,space in (('Title',20,23,9),('Heading1',14,17,10),('Heading2',11.5,14,7),
                                   ('BodyReport',10.3,13.1,7),('CaptionReport',8.2,10.2,7)):
        styles[name] = ParagraphStyle(name,fontName='ReportArialBold' if name.startswith('Heading') else 'ReportArial',
                                     fontSize=size,leading=leading,spaceAfter=space,
                                     keepWithNext=name.startswith('Heading') or name=='Title')
    cell = ParagraphStyle('Cell',parent=styles['CaptionReport'],spaceAfter=0)
    story = []
    for item in items:
        kind = item['type']
        if kind=='paragraph':
            story.append(Paragraph(item['text'],styles[item['style']]))
        elif kind=='break':
            story.append(PageBreak())
        elif kind=='image':
            image = Image(item['file'],width=item['width']*inch,height=item['height']*inch,hAlign='LEFT')
            image.keepWithNext = True
            story.extend([image,Spacer(1,4)])
        elif kind=='table':
            formatted = [[Paragraph(f'<b>{value}</b>' if i==0 else value,cell) for value in row]
                         for i,row in enumerate(item['rows'])]
            table = Table(formatted,colWidths=[w*inch for w in item['widths']],repeatRows=1,hAlign='LEFT')
            table.setStyle(TableStyle([
                ('BACKGROUND',(0,0),(-1,0),colors.HexColor('#e3eef3')),
                ('GRID',(0,0),(-1,-1),.35,colors.HexColor('#d9d9d9')),
                ('VALIGN',(0,0),(-1,-1),'MIDDLE'),
                ('TOPPADDING',(0,0),(-1,-1),4),('BOTTOMPADDING',(0,0),(-1,-1),4),
            ]))
            story.extend([table,Spacer(1,9)])

    def footer(canvas,document):
        canvas.setFont('ReportArial',8)
        canvas.drawString(.62*inch,.32*inch,'HeadlineHunters | CIS 5190 | Group 151595')
        canvas.drawRightString(7.88*inch,.32*inch,str(document.page))

    report = SimpleDocTemplate(str(path),pagesize=(8.5*inch,11*inch),leftMargin=.55*inch,
                               rightMargin=.55*inch,topMargin=.5*inch,bottomMargin=.55*inch,
                               title='HeadlineHunters News Source Classification',
                               author='Geyang Wu; Yongyan Zhou; Jiayi Pan')
    report.build(story,onFirstPage=footer,onLaterPages=footer)
