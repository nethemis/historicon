#!/bin/bash
# Start sharing Label Studio via zrok with a persistent URL
# URL: https://historiconlabel.share.zrok.io
#
# Prerequisites (one-time setup):
#   brew install zrok
#   zrok enable
#   zrok reserve public http://localhost:8080 --unique-name historiconlabel
#
# Usage:
#   ./label_studio/start_sharing.sh
#
# Stop sharing with Ctrl+C. The URL reservation persists across restarts.

echo "🚀 Sharing Label Studio at https://historiconlabel.share.zrok.io"
echo "   Press Ctrl+C to stop sharing"
echo ""

zrok share reserved historiconlabel