#include <zephyr/kernel.h>
#include <zephyr/sys/printk.h>

#include "debug.h"
#include "int8_nn.h"
#include "mailbox.h"
#include "roles.h"


namespace {

AutoRoleState state;
Mailbox mailbox;

uint16_t seq = 0;


// 每个状态测试时间
constexpr int TEST_TIME_MS = 30000;


// 模拟传感器数据
void generate_sensor(
    int8_t* sensor,
    uint8_t* mask)
{
    for(int i=0;i<AUTOROLE_SENSOR_DIM;i++)
    {
        sensor[i]=(seq+i*7)%64-32;
        mask[i]=1;
    }
}


// 单次推理
void run_inference()
{
    int8_t sensor[AUTOROLE_SENSOR_DIM];
    uint8_t mask[AUTOROLE_SENSOR_DIM];


    generate_sensor(sensor,mask);


    mailbox_tick(&mailbox,4);


    autorole_step(
        &state,
        sensor,
        mask,
        &mailbox
    );


    seq++;


}


// 测试某一个角色

void test_role(Role role)
{

    printk("\n====================\n");
    printk("POWER TEST ROLE: %s\n",
           role_name(role));
    printk("====================\n");


    uint32_t start=k_uptime_get();



    while(
        k_uptime_get()-start
        <
        TEST_TIME_MS)
    {


        run_inference();


        RoleBehavior b =
            role_behavior(role);



        /*
         * 根据角色模拟不同工作频率
         */

        int sleep_time =
            b.sample_period * 250;


        k_sleep(
            K_MSEC(sleep_time)
        );


    }


}



}



int main(void)
{

    debug_init();

    mailbox_init(&mailbox);

    autorole_init(&state);



    printk(
      "AutoRole Power Profiling Start\n"
    );


    while(1)
    {


        test_role(Role::SLEEP);


        test_role(Role::SENTINEL);


        test_role(Role::SCOUT);


        test_role(Role::RELAY);


        test_role(Role::REPORTER);


    }


    return 0;
}
