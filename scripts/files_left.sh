echo Total files to transcribe: $(ls -l inputs/*mp3 | wc -l)
echo Total files transcribed: $(ls -l transcripts_elevenlabs/*.txt | wc -l)
echo Files left:  $(($(ls inputs/*.mp3 2>/dev/null | wc -l) - $(ls transcripts_elevenlabs | wc -l)))