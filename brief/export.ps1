$ErrorActionPreference='Stop'
$base=(Resolve-Path brief).Path
$word=New-Object -ComObject Word.Application
$word.Visible=$false
try {
 $doc=$word.Documents.Open("$base\模仿学习与答辩准备.docx",$false,$true)
 $doc.Repaginate()
 $pages=$doc.ComputeStatistics(2)
 Write-Output "pages $pages"
 for($i=1;$i -le $pages;$i++){
 $r=$doc.GoTo(1,1,$i)
 Write-Output $doc.Range($r.Start,[Math]::Min($r.Start+18,$doc.Content.End)).Text
 }
 $doc.ExportAsFixedFormat("$base\模仿学习与答辩准备.pdf",17)
}finally{if($doc){$doc.Close(0)};$word.Quit()}
$ppt=New-Object -ComObject PowerPoint.Application
try{
 $show=$ppt.Presentations.Open("$base\生存决策.pptx",-1,0,0)
 foreach($sl in $show.Slides){
  $sl.Export("$base\pp$($sl.SlideIndex).png",'PNG',960,540)
  foreach($shape in $sl.Shapes){
   if($shape.HasTextFrame -and $shape.TextFrame.HasText -and $shape.TextFrame.TextRange.BoundHeight -gt ($shape.Height+2)){
    Write-Output "$($sl.SlideIndex) $($shape.Name) overflow"
   }
  }
 }
 $show.SaveAs("$base\生存决策.pdf",32)
}finally{if($show){$show.Close()}}
