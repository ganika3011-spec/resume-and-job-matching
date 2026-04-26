document.addEventListener('DOMContentLoaded', () => {
    const fileInput = document.getElementById('file-upload');
    const uploadZone = document.getElementById('upload-zone');
    const fileNameDisplay = document.getElementById('file-name');
    const submitBtn = document.getElementById('submit-btn');
    const form = document.getElementById('upload-form');
    const loadingOverlay = document.getElementById('loading-overlay');
    const toggleSingleBtn = document.getElementById('toggle-single');
    const toggleBulkBtn = document.getElementById('toggle-bulk');
    const jobReqContainer = document.getElementById('job-req-container');
    const uploadSubtext = document.getElementById('upload-subtext');
    const modeInput = document.getElementById('mode-input');

    let currentMode = 'single';

    if (toggleSingleBtn && toggleBulkBtn) {
        toggleSingleBtn.addEventListener('click', () => setMode('single'));
        toggleBulkBtn.addEventListener('click', () => setMode('bulk'));
    }

    function setMode(mode) {
        currentMode = mode;
        modeInput.value = mode;
        fileInput.value = ''; // Clear file input on switch
        fileNameDisplay.style.display = 'none';
        submitBtn.disabled = true;

        if (mode === 'single') {
            toggleSingleBtn.classList.add('active');
            toggleBulkBtn.classList.remove('active');
            jobReqContainer.style.display = 'block'; // Show for matching in single mode
            uploadSubtext.textContent = 'Supports PDF and TXT files';
            fileInput.accept = '.pdf, .txt';
        } else {
            toggleBulkBtn.classList.add('active');
            toggleSingleBtn.classList.remove('active');
            jobReqContainer.style.display = 'block';
            uploadSubtext.textContent = 'Supports CSV and XLSX files';
            fileInput.accept = '.csv, .xlsx';
        }
    }

    // Prevent default drag behaviors
    ['dragenter', 'dragover', 'dragleave', 'drop'].forEach(eventName => {
        uploadZone.addEventListener(eventName, preventDefaults, false);
        document.body.addEventListener(eventName, preventDefaults, false);
    });

    function preventDefaults(e) {
        e.preventDefault();
        e.stopPropagation();
    }

    // Highlight drop zone when item is dragged over it
    ['dragenter', 'dragover'].forEach(eventName => {
        uploadZone.addEventListener(eventName, highlight, false);
    });

    ['dragleave', 'drop'].forEach(eventName => {
        uploadZone.addEventListener(eventName, unhighlight, false);
    });

    function highlight(e) {
        uploadZone.classList.add('dragover');
    }

    function unhighlight(e) {
        uploadZone.classList.remove('dragover');
    }

    // Handle dropped files
    uploadZone.addEventListener('drop', handleDrop, false);

    function handleDrop(e) {
        let dt = e.dataTransfer;
        let files = dt.files;

        if (files.length) {
            fileInput.files = files;
            updateFileName();
        }
    }

    // Handle file selection via click
    fileInput.addEventListener('change', updateFileName);

    function updateFileName() {
        if (fileInput.files.length > 0) {
            const fileName = fileInput.files[0].name.toLowerCase();
            let isValid = false;

            if (currentMode === 'single' && (fileName.endsWith('.pdf') || fileName.endsWith('.txt'))) {
                isValid = true;
            } else if (currentMode === 'bulk' && (fileName.endsWith('.csv') || fileName.endsWith('.xlsx'))) {
                isValid = true;
            }

            if (isValid) {
                fileNameDisplay.textContent = `Selected: ${fileInput.files[0].name}`;
                fileNameDisplay.style.color = 'var(--success)';
                fileNameDisplay.style.display = 'block';
                submitBtn.disabled = false;
            } else {
                fileNameDisplay.textContent = currentMode === 'single' ? 'Please select a PDF or TXT file.' : 'Please select a CSV or XLSX file.';
                fileNameDisplay.style.color = '#ef4444';
                fileNameDisplay.style.display = 'block';
                submitBtn.disabled = true;
            }
        } else {
            fileNameDisplay.style.display = 'none';
            submitBtn.disabled = true;
        }
    }

    // Show loading spinner on form submit
    form.addEventListener('submit', (e) => {
        if (fileInput.files.length > 0) {
            submitBtn.disabled = true;
            loadingOverlay.style.display = 'flex';
        }
    });
});
