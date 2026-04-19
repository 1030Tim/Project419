import cv2
import mediapipe as mp
import pandas as pd
import numpy as np
import math
import time
#mail = eval(input("please enter your gmail"))
global count
try:
    df = pd.read_csv("data.csv",encoding = False)
    count = df.shape[0]

except:
    df = pd.DataFrame(columns=["neck_angle","neck_mode","knee_angle","knee_mode",
                               "timestamp","shldr_diff","hip_diff"
                               ,"angle_l_leg","angle_r_leg"
                               ,"angle_l_arm","angle_r_arm"])
    count = 0
    

class AdvancedPostureAnalyzer:
    def __init__(self):
        global count
        self.mp_pose = mp.solutions.pose
        self.pose = self.mp_pose.Pose(
            static_image_mode=True,
            model_complexity=2,
            enable_segmentation=False,
            min_detection_confidence=0.5
        )
        self.COLOR_OK = (0, 255, 0)
        self.COLOR_WARN = (0, 255, 255) # Yellow
        self.COLOR_BAD = (0, 0, 255)    # Red

    def calculate_angle(self, a, b, c):
        global count
        """ 計算三點夾角 (B為頂點), 回傳角度 0~180 """
        a = np.array(a)
        b = np.array(b)
        c = np.array(c)
        
        # 計算向量 BA 和 BC
        ba = a - b
        bc = c - b
        
        cosine_angle = np.dot(ba, bc) / (np.linalg.norm(ba) * np.linalg.norm(bc))
        angle = np.arccos(np.clip(cosine_angle, -1.0, 1.0))
        return np.degrees(angle)

    def draw_analysis(self, image, points, angle, label, color, pos):
        global count
        """ 輔助繪圖函式 """
        # 畫線
        cv2.line(image, (int(points[0][0]), int(points[0][1])), (int(points[1][0]), int(points[1][1])), color, 2)
        cv2.line(image, (int(points[1][0]), int(points[1][1])), (int(points[2][0]), int(points[2][1])), color, 2)
        # 畫點
        for p in points:
            cv2.circle(image, (int(p[0]), int(p[1])), 5, (255, 255, 255), -1)
        # 寫字
        cv2.putText(image, f"{label}: {int(angle)}deg", pos, cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

    def analyze_front(self, image):
        global count
        h, w, _ = image.shape
        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        results = self.pose.process(image_rgb)

        if not results.pose_landmarks:
            return image

        lm = results.pose_landmarks.landmark
        def get_pt(index): return [lm[index].x * w, lm[index].y * h]

        # --- 初始化文字排版游標 (從左上角 y=30 開始) ---
        y_pos = 30 
        x_pos = 20
        line_height = 35 # 每一行文字的高度間距

        # ----------------------------
        # 1. 高低肩 (Uneven Shoulders)
        # ----------------------------
        l_shldr, r_shldr = get_pt(11), get_pt(12)
        shldr_slope = math.degrees(math.atan2(r_shldr[1]-l_shldr[1], r_shldr[0]-l_shldr[0]))
        shldr_diff = abs(shldr_slope if abs(shldr_slope) < 90 else 180 - abs(shldr_slope))
        
        shldr_status = "Shoulders OK"
        shldr_color = self.COLOR_OK
        
        if shldr_diff > 3:
            shldr_status = "Uneven Shoulders" # 顯示症狀名稱
            shldr_color = self.COLOR_BAD
            
        # 畫線
        cv2.line(image, (int(l_shldr[0]), int(l_shldr[1])), (int(r_shldr[0]), int(r_shldr[1])), shldr_color, 2)
        # 顯示文字 (兩行：角度 + 狀態)
        cv2.putText(image, f"Shoulder Tilt: {shldr_diff:.1f}", (x_pos, y_pos), cv2.FONT_HERSHEY_SIMPLEX, 0.7, shldr_color, 2)
        y_pos += line_height
        cv2.putText(image, f"Status: {shldr_status}", (x_pos, y_pos), cv2.FONT_HERSHEY_SIMPLEX, 0.7, shldr_color, 2)
        y_pos += (line_height + 10) # 加一點額外間距區隔下一區塊
        
        # ------------------------------------
        # 2. 骨盆傾斜 / 長短腳 (Pelvic / Leg Diff)
        # ------------------------------------
        l_hip, r_hip = get_pt(23), get_pt(24)
        hip_slope = math.degrees(math.atan2(r_hip[1]-l_hip[1], r_hip[0]-l_hip[0]))
        hip_diff = abs(hip_slope if abs(hip_slope) < 90 else 180 - abs(hip_slope))
        try:# 骨盆前傾斜
            df.loc[count,"shldr_diff"] = str(hip_diff)
        except:
            df.loc[count,"shldr_diff"] = hip_diff
        
        
        hip_status = "Pelvis OK"
        hip_color = self.COLOR_OK
        flag = 0
        if hip_diff > 3:
            hip_color = self.COLOR_BAD
            # 判斷長短腳 (y越小代表越高)
            if l_hip[1] < r_hip[1]: 
                hip_status = "R-Leg Short (Tilt)" # 左髖高 -> 右腳短
                flag = 1
            else:
                hip_status = "L-Leg Short (Tilt)" # 右髖高 -> 左腳短
                flag = 1
        try:
            df.loc[count,"angle_l_leg"] = hip_status
            df.loc[count,"angle_r_leg"] = hip_status
        except:
            if flag:
                df.loc[count,"angle_l_leg"] = 1
                df.loc[count,"angle_r_leg"] = 1
            else:
                df.loc[count,"angle_l_leg"] = 0
                df.loc[count,"angle_r_leg"] = 0
        
        cv2.line(image, (int(l_hip[0]), int(l_hip[1])), (int(r_hip[0]), int(r_hip[1])), hip_color, 2)
        
        cv2.putText(image, f"Hip Tilt: {hip_diff:.1f}", (x_pos, y_pos), cv2.FONT_HERSHEY_SIMPLEX, 0.7, hip_color, 2)
        y_pos += line_height
        cv2.putText(image, f"Status: {hip_status}", (x_pos, y_pos), cv2.FONT_HERSHEY_SIMPLEX, 0.7, hip_color, 2)
        y_pos += (line_height + 10)

        # -----------------------------
        # 3. X/O 型腿 (Knee Valgus/Varus)
        # -----------------------------
        angle_l_leg = self.calculate_angle(get_pt(23), get_pt(25), get_pt(27)) 
        angle_r_leg = self.calculate_angle(get_pt(24), get_pt(26), get_pt(28))
        avg_leg_angle = (angle_l_leg + angle_r_leg) / 2
        
        leg_status = "Legs Alignment OK"
        leg_color = self.COLOR_OK
        
        if avg_leg_angle < 170:
            leg_status = "X-Type Legs (Valgus)"
            leg_color = self.COLOR_BAD
        elif avg_leg_angle > 185: # 調整稍微寬鬆一點
             leg_status = "O-Type Legs (Varus)" 
             leg_color = self.COLOR_WARN

        # 輔助圖畫在下面，文字寫在左上清單
        self.draw_analysis(image, [get_pt(23), get_pt(25), get_pt(27)], angle_l_leg, "L", leg_color, (20, h-100))
        self.draw_analysis(image, [get_pt(24), get_pt(26), get_pt(28)], angle_r_leg, "R", leg_color, (w-150, h-100))
        
        cv2.putText(image, f"Avg Leg Angle: {avg_leg_angle:.1f}", (x_pos, y_pos), cv2.FONT_HERSHEY_SIMPLEX, 0.7, leg_color, 2)
        y_pos += line_height
        cv2.putText(image, f"Status: {leg_status}", (x_pos, y_pos), cv2.FONT_HERSHEY_SIMPLEX, 0.7, leg_color, 2)
        y_pos += (line_height + 10)

        # ----------------------------
        # 4. 手肘外翻 (Cubitus Valgus)
        # ----------------------------
        angle_l_arm = self.calculate_angle(get_pt(11), get_pt(13), get_pt(15))
        angle_r_arm = self.calculate_angle(get_pt(12), get_pt(14), get_pt(16))
        
        arm_status = "Arm Alignment OK"
        arm_color = self.COLOR_OK
        
        # 正常提攜角約 165-175，小於 160 視為外翻過大
        if angle_l_arm < 160 or angle_r_arm < 160:
            arm_status = "Cubitus Valgus (Elbow)"
            arm_color = self.COLOR_WARN
            
        self.draw_analysis(image, [get_pt(11), get_pt(13), get_pt(15)], angle_l_arm, "L", arm_color, (20, h-50))
        self.draw_analysis(image, [get_pt(12), get_pt(14), get_pt(16)], angle_r_arm, "R", arm_color, (w-150, h-50))
        
        cv2.putText(image, f"Status: {arm_status}", (x_pos, y_pos), cv2.FONT_HERSHEY_SIMPLEX, 0.7, arm_color, 2)
        
        return image

    def analyze_side(self, image):
    
        global count


        h, w, _ = image.shape
        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        results = self.pose.process(image_rgb)

        if not results.pose_landmarks:
            
            return image

        lm = results.pose_landmarks.landmark
        def get_pt(index): 
            return [lm[index].x * w, lm[index].y * h]

        # --- 自動判斷面向 ---
        l_vis, r_vis = lm[11].visibility, lm[12].visibility
        if l_vis > r_vis: # 左側 (人面向左邊)
            ear, shoulder, hip, knee, ankle = 7, 11, 23, 25, 27
            view = "Left Side View"
        else: # 右側 (人面向右邊)
            ear, shoulder, hip, knee, ankle = 8, 12, 24, 26, 28
            view = "Right Side View"

        
        pt_ear = get_pt(ear)
        pt_shoulder = get_pt(shoulder)
        pt_hip = get_pt(hip)
        pt_knee = get_pt(knee)
        pt_ankle = get_pt(ankle)

        # --- 文字排版初始化 ---
        x_pos = 20
        y_pos = 40
        line_height = 35

        # 顯示當前視角
        cv2.putText(image, view, (x_pos, y_pos), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (200, 200, 200), 2)
        y_pos += 45 # 標題和內容空大一點

        # ----------------------------
        # 1. 烏龜頸 (Forward Head)
        # ----------------------------
        vertical_pt = [pt_shoulder[0], pt_shoulder[1] - 100]
        neck_angle = self.calculate_angle(pt_ear, pt_shoulder, vertical_pt)
        
        neck_status = "Neck Position OK"
        neck_color = self.COLOR_OK
        
        if neck_angle > 30: 
             neck_status = "Forward Head (Turtle Neck)"
             neck_color = self.COLOR_BAD
        elif neck_angle > 15:
             neck_status = "Slight Forward Head"
             neck_color = self.COLOR_WARN
        df.loc[count,"neck_angle"] = round(neck_angle,2)
        df.loc[count,"neck_mode"] = "Forward Head (Turtle Neck)" if neck_angle>30 else "Slight Forward Head"
        
        # 畫圖 (輔助線畫在身體上)
        cv2.line(image, (int(pt_shoulder[0]), int(pt_shoulder[1])), (int(pt_ear[0]), int(pt_ear[1])), neck_color, 4)
        # 正確的寫法
        cv2.line(image, (int(pt_shoulder[0]), int(pt_shoulder[1])), (int(vertical_pt[0]), int(vertical_pt[1])), (255, 255, 0), 2)
        
        # 寫字 (資訊寫在左上角清單)
        cv2.putText(image, f"Neck Angle: {int(neck_angle)} deg", (x_pos, y_pos), cv2.FONT_HERSHEY_SIMPLEX, 0.7, neck_color, 2)
        y_pos += line_height
        cv2.putText(image, f"Status: {neck_status}", (x_pos, y_pos), cv2.FONT_HERSHEY_SIMPLEX, 0.7, neck_color, 2)
        y_pos += (line_height + 10) # 區塊間距

        # ----------------------------
        # 2. 圓肩 (Rounded Shoulder)
        # ----------------------------
        # 邏輯：看肩膀 X 是否明顯超過 髖部 X
        shoulder_hip_offset = pt_shoulder[0] - pt_hip[0]
        
        is_rounded = False
        # 根據面向判斷正負值
        if view == "Left Side View" and shoulder_hip_offset < -20: is_rounded = True
        if view == "Right Side View" and shoulder_hip_offset > 20: is_rounded = True
        
        rs_status = "Shoulder Position OK"
        rs_color = self.COLOR_OK
        if is_rounded:
            rs_status = "Rounded Shoulders"
            rs_color = self.COLOR_WARN # 圓肩通常列為黃色警告，除非很嚴重

        df.loc[count,"shldr_diff"] = round(shoulder_hip_offset,2)
        
        
        # 畫圖
        cv2.line(image, (int(pt_shoulder[0]), int(pt_shoulder[1])), (int(pt_hip[0]), int(pt_hip[1])), rs_color, 2)
        
        # 寫字
        cv2.putText(image, f"Shoulder-Hip Align", (x_pos, y_pos), cv2.FONT_HERSHEY_SIMPLEX, 0.7, rs_color, 2)
        y_pos += line_height
        cv2.putText(image, f"Status: {rs_status}", (x_pos, y_pos), cv2.FONT_HERSHEY_SIMPLEX, 0.7, rs_color, 2)
        y_pos += (line_height + 10)

        # ----------------------------
        # 3. 反曲膝 / 膝蓋檢測
        # ----------------------------
        knee_angle = self.calculate_angle(pt_hip, pt_knee, pt_ankle)
        
        knee_status = "Knee Normal"
        knee_color = self.COLOR_OK
        
        # 正常站立膝蓋約 170~180 度 (取決於 MediaPipe 點位內夾角)
        # 如果角度很小，代表膝蓋彎曲 (Standing Knee Flexion)
        # 如果角度過大或異常，可能是反曲 (但 2D 較難精確判斷反曲，這裡主要抓沒站直)
        
        if knee_angle < 165:
            knee_status = "Knee Flexion (Bent)"
            knee_color = self.COLOR_WARN
        
        
        try:
            df.loc[count,"knee_angle"] = str("oqnonfo")
            print("==================")
        except:
            df.loc[count,"knee_angle"] = 45678
            print("=================")

        try:
            df.loc[count,"knee_mode"] = 0.0 if knee_angle<165 else 1.0
        except:
            df.loc[count,"knee_mode"] = "0.0" if knee_angle<165 else "1.0"
        
        # 畫圖
        self.draw_analysis(image, [pt_hip, pt_knee, pt_ankle], knee_angle, "", knee_color, (0,0)) # 文字位置不重要因為draw_analysis只畫輔助點
        
        # 寫字
        cv2.putText(image, f"Knee Angle: {int(knee_angle)} deg", (x_pos, y_pos), cv2.FONT_HERSHEY_SIMPLEX, 0.7, knee_color, 2)
        y_pos += line_height
        cv2.putText(image, f"Status: {knee_status}", (x_pos, y_pos), cv2.FONT_HERSHEY_SIMPLEX, 0.7, knee_color, 2)

        return image

def main():
    global count
    cap = cv2.VideoCapture(1)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    
    analyzer = AdvancedPostureAnalyzer()
    print("=== Advanced Posture System ===")
    print("Press 'f' for Front View, 's' for Side View, 'q' to Quit")

    while True:
        ret, frame = cap.read()
        if not ret: break
        
        display = frame.copy()
        cv2.putText(display, "Press 'f' (Front) / 's' (Side) / 'q'", (20, 700), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255,255,255), 2)
        cv2.imshow("Preview", display)
        
        key = cv2.waitKey(1) & 0xFF
        if key == ord('f') or key == ord('s'):
            
            try:
                df.loc[count,"timestamp"] = str(count)
            except:
                df.loc[count,"timestamp"] = float(count)
                

            mode = "Front" if key == ord('f') else "Side"
            # 倒數
            for i in range(3, 0, -1):
                print(f"Capturing in {i}...")
                cv2.waitKey(1000)
            
            ret, clean_frame = cap.read()
            if not ret: break
            
            if mode == "Front":
                res = analyzer.analyze_front(clean_frame)
                name = "result_front_adv.jpg"

                
                
            else:
                res = analyzer.analyze_side(clean_frame)
                name = "result_side_adv.jpg"
            
            cv2.imshow("Result", res)
            cv2.imwrite(name, res)
            print(f"Saved {name}")
            cv2.waitKey(0)
            cv2.destroyWindow("Result")
            count+=1
            
        elif key == ord('q'):
            df.to_csv("data.csv",index = False)
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()