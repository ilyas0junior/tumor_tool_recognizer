import torch  # Add this line at the top with other imports
from model import TumorRiskModel
from preprocess import load_dicom, preprocess_image
from database import TumorDatabase
import sys
from PyQt5.QtWidgets import (QApplication, QMainWindow, QLabel, 
                            QPushButton, QVBoxLayout, QWidget,
                            QFileDialog, QProgressBar)
from PyQt5.QtCore import Qt
from model import TumorRiskModel
from preprocess import load_dicom, preprocess_image
from database import TumorDatabase

class TumorApp(QMainWindow):
    def __init__(self):
        super().__init__()
        self.model = self._load_model()
        self.db = TumorDatabase()
        self.init_ui()

    def _load_model(self):
        model = TumorRiskModel()
        model.load_state_dict(torch.load('model_weights.pth'))
        model.eval()
        return model

    def init_ui(self):
        self.setWindowTitle("Tumor Risk Analyzer")
        self.setGeometry(100, 100, 800, 600)

        # Widgets
        self.btn_load = QPushButton("Load DICOM")
        self.btn_load.clicked.connect(self.load_image)
        self.label_img = QLabel()
        self.label_img.setAlignment(Qt.AlignCenter)
        self.label_result = QLabel("Results will appear here")
        self.progress = QProgressBar()

        # Layout
        layout = QVBoxLayout()
        layout.addWidget(self.btn_load)
        layout.addWidget(self.label_img)
        layout.addWidget(self.progress)
        layout.addWidget(self.label_result)

        container = QWidget()
        container.setLayout(layout)
        self.setCentralWidget(container)

    def load_image(self):
        path, _ = QFileDialog.getOpenFileName(self, "Open DICOM", "", "DICOM (*.dcm)")
        if path:
            self.progress.setValue(30)
            img = load_dicom(path)
            tensor = preprocess_image(img)
            
            self.progress.setValue(60)
            with torch.no_grad():
                risk, stage = self.model(tensor)
                features = self.model.conv2(tensor)  # Extract features
            
            self.progress.setValue(80)
            self.db.add_case(path, risk.item(), torch.argmax(stage).item(), features.numpy())
            
            self.progress.setValue(100)
            self.label_result.setText(
                f"Risk: {risk.item()*100:.2f}%\n"
                f"Predicted Stage: {torch.argmax(stage).item() + 1}\n"
                f"Saved to database."
            )

if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = TumorApp()
    window.show()
    sys.exit(app.exec_())