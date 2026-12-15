// Прошивка базового приёмника: пока только заставка в USB-порт раз в секунду.
#include <Arduino.h>

void setup() {
  Serial.begin(115200);
}

void loop() {
  Serial.println("SM base 0.1.0");
  delay(1000);
}
